"""Request-slot Vibe client for the unmodified Hermes provider interface."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
from vibe_bridge.provider_services import turn_services
from vibe_bridge.provider_turn import ProviderTurn

class AsyncCleanNoToolClient:
    HERMES_SKIP_TRANSPORT_WRAP = True
    def __init__(self, sync_client):
        self._sync_client = sync_client
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
    async def create(self, **kwargs):
        import asyncio
        return await asyncio.to_thread(self._sync_client.create, **kwargs)
    def close(self):
        return self._sync_client.close()

def _cancelled_error():
    from vibe_bridge.completion_driver import DriverError
    error = DriverError('turn cancelled')
    error.acp_failure = 'cancelled'
    return error


class CleanNoToolClient:
    HERMES_ASYNC_CLIENT = AsyncCleanNoToolClient
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True
    def __init__(self, api_key, settings):
        self._key = api_key
        self._settings = settings
        self._turn = None
        self._cancelled = False
        self._lock = threading.RLock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
    def _services(self, tools, *, timeouts=None):
        return turn_services(tools, timeouts=timeouts, credential_resolver=lambda:self._key,
                             scratch=tempfile.gettempdir(), project=str(Path(__file__).resolve().parent.parent),
                             vibe=self._settings['vibe'], python=self._settings['python'])
    @staticmethod
    def _is_tool_handoff(result):
        if isinstance(result, list):
            return any(getattr(choice, 'finish_reason', None) == 'tool_calls'
                       for chunk in result for choice in (getattr(chunk, 'choices', None) or []))
        return any(getattr(choice, 'finish_reason', None) == 'tool_calls'
                   for choice in (getattr(result, 'choices', None) or []))
    def create(self, **kwargs):
        # Hermes auxiliary vision sends a single user message without a system
        # prompt. This standalone client can supply one without altering the
        # agent-owned conversation or relaxing the context import validator.
        messages = kwargs.get('messages')
        if (isinstance(messages, list) and len(messages) == 1
                and isinstance(messages[0], dict)
                and messages[0].get('role') == 'user'
                and isinstance(messages[0].get('content'), list)
                and any(isinstance(part, dict) and part.get('type') == 'image_url'
                        for part in messages[0]['content'])
                and not kwargs.get('tools')):
            kwargs = dict(kwargs)
            kwargs['messages'] = [
                {'role': 'system', 'content': 'You are a helpful assistant. Analyze the image and answer the user accurately.'},
                *messages,
            ]
        with self._lock:
            if self._turn is None:
                # A late result must not resurrect a stopped conversation.
                if self._cancelled and messages and messages[-1].get('role') == 'tool':
                    raise _cancelled_error()
                self._cancelled = False
                owner = SimpleNamespace(interrupt=lambda **kw: self._finish(turn, cancelled=True))
                self._turn = ProviderTurn(owner, services_factory=self._services)
            turn = self._turn
        try:
            result = turn.create(**kwargs)
            with self._lock:
                if self._turn is not turn:
                    raise _cancelled_error()
            if not self._is_tool_handoff(result):
                self._finish(turn)
            return result
        except BaseException as exc:
            self._finish(turn, cancelled=getattr(exc, 'acp_failure', None) == 'cancelled')
            raise
    def _finish(self, turn=None, *, cancelled=False):
        with self._lock:
            if turn is None:
                turn = self._turn
            if turn is None or self._turn is not turn:
                return
            if cancelled and hasattr(turn, 'mark_cancelled'):
                turn.mark_cancelled()
            self._turn = None
            self._cancelled = cancelled
        turn.shutdown()

    def cancel(self):
        self._finish(cancelled=True)

    def close(self):
        """Release request-scoped resources without cancelling the parked turn.

        Turn ownership and explicit cancellation belong to the conversation,
        not to Hermes's short-lived request-client cleanup.
        """
