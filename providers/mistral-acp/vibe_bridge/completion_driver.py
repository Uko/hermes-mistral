"""Experimental one-turn OpenAI-shape adapter: structured broker calls only."""
import json
import queue
import secrets
import string
import threading
import time
from types import SimpleNamespace
from vibe_bridge.broker import BridgeError
from vibe_bridge.tool_identity import tool_call_identity
from vibe_bridge.timeout_policy import TurnTimeouts


class DriverError(RuntimeError):
    pass


class CompletionDriver:
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, broker, session, sid, *, timeout=180, timeouts=None, interrupt_owner=None, context_guard=None,
                 initial_prompt_tokens=None, recovery_prompt=None, recovered_tool_calls=()):
        self.broker, self.session, self.sid = broker, session, sid
        self._timeouts = timeouts if timeouts is not None else TurnTimeouts.legacy(timeout)
        self.timeout = self._timeouts.turn
        self.initial_prompt_tokens = initial_prompt_tokens
        self._recovery_prompt = recovery_prompt
        self._recovered_tool_calls = frozenset(
            tool_call_identity(name, arguments) for _, name, arguments in recovered_tool_calls
        )
        self._context_guard = context_guard
        self._interrupt_owner = interrupt_owner
        self._finished = queue.Queue(maxsize=1)
        self._started = False
        self._pending = None
        self._pending_wire = None
        self._done = False
        self._turn_started = None
        self._model_started = None
        self._tool_started = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def _run(self, text):
        try:
            self._finished.put(('ok', self.session.prompt(
                self.sid, text, timeout=self._timeouts.turn)))
        except Exception as exc:
            self._finished.put(('error', type(exc).__name__))

    def _deadline(self):
        deadlines = [self._turn_started + self._timeouts.turn]
        if self._model_started is not None:
            deadlines.append(self._model_started + self._timeouts.model_idle)
        if self._tool_started is not None:
            deadlines.append(self._tool_started + self._timeouts.tool_wait)
        return min(deadlines)

    def _raise_if_expired(self, *, include_model=True, include_tool=True):
        if self._turn_started is None:
            return
        now = time.monotonic()
        if now - self._turn_started >= self._timeouts.turn:
            raise DriverError('Vibe turn timed out')
        if include_tool and self._tool_started is not None \
                and now - self._tool_started >= self._timeouts.tool_wait:
            raise DriverError('Vibe tool turn timed out')
        if include_model and self._model_started is not None \
                and now - self._model_started >= self._timeouts.model_idle:
            raise DriverError('Vibe model turn timed out')

    def create(self, *, model, messages, stream=False, **kwargs):
        if self._done:
            raise DriverError('session turn already completed')
        if not self._started:
            self._raise_if_expired()
            if self._context_guard is None or self._context_guard(self.session, self.sid, messages) is not True:
                raise DriverError('verified context handoff required before prompting')
            if self._recovery_prompt is not None:
                users = [self._recovery_prompt]
            else:
                users = [m.get('content') for m in messages if isinstance(m, dict) and m.get('role') == 'user']
            if not users or not isinstance(users[-1], (str, list)):
                raise DriverError('missing user message')
            self._started = True
            self._turn_started = self._model_started = time.monotonic()
            threading.Thread(target=self._run, args=(users[-1],), daemon=True).start()
        elif self._pending is not None:
            self._raise_if_expired(include_model=False)
            matches = [m for m in messages if isinstance(m, dict) and m.get('role') == 'tool'
                       and m.get('tool_call_id') == self._pending_wire]
            if len(matches) != 1 or not isinstance(matches[0].get('content'), str):
                tool_rows = [m for m in messages if isinstance(m, dict) and m.get('role') == 'tool']
                details = f' (tool_rows={len(tool_rows)}, id_matches={len(matches)}, content_types={[type(m.get("content")).__name__ for m in matches]})'
                raise DriverError('missing or ambiguous matching tool result' + details)
            try:
                self.broker.resolve(self._pending, matches[0]['content'])
            except BridgeError as exc:
                raise DriverError('tool call expired') from exc
            self._pending = None
            self._tool_started = None
            self._model_started = time.monotonic()
            self._raise_if_expired(include_tool=False)
        else:
            raise DriverError('unexpected completion request')
        while True:
            self._raise_if_expired()
            try:
                kind, value = self._finished.get_nowait()
            except queue.Empty:
                kind = None
            if kind is not None:
                self._done = True
                if kind != 'ok':
                    raise DriverError('ACP prompt failed: ' + value)
                text, reason = value
                if reason != 'end_turn':
                    raise DriverError('ACP prompt stopped without completing')
                return self._completion(model, text, None, stream, usage=getattr(value, 'usage', None),
                                        context_tokens=getattr(value, 'context_tokens', None),
                                        initial_prompt_tokens=self.initial_prompt_tokens)
            remaining = max(0, self._deadline() - time.monotonic())
            try:
                call = self.broker.next_call(timeout=min(.05, remaining))
            except BridgeError:
                continue
            if self._interrupt_owner is None:
                self.broker.cancel_call(call.id)
                raise DriverError('tool handoff requires a bound interrupt owner')
            if tool_call_identity(call.name, call.arguments) in self._recovered_tool_calls:
                self.broker.cancel_call(call.id)
                raise DriverError('recovered tool call attempted to execute twice')
            if not self.broker.on_cancel(call.id, self._interrupt_owner):
                continue
            self._pending = call.id
            self._pending_wire = ''.join(secrets.choice(string.ascii_letters + string.digits) for _ in range(9))
            self._model_started = None
            self._tool_started = time.monotonic()
            tool = SimpleNamespace(id=self._pending_wire, type='function', function=SimpleNamespace(name=call.name, arguments=json.dumps(call.arguments)))
            return self._completion(model, None, [tool], stream)

    @staticmethod
    def _completion(model, text, tools, stream, usage=None, context_tokens=None, initial_prompt_tokens=None):
        message = SimpleNamespace(role='assistant', content=text, tool_calls=tools, reasoning=None,
                                  reasoning_content=None, reasoning_details=None)
        normalized_usage = CompletionDriver._usage(usage, context_tokens)
        if normalized_usage is not None and type(initial_prompt_tokens) is int and initial_prompt_tokens > 0:
            normalized_usage.initial_prompt_tokens = initial_prompt_tokens
        result = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='tool_calls' if tools else 'stop')],
                                 model=model, usage=normalized_usage)
        if stream:
            # Reuse Hermes's shape conversion only; no text-to-tool parsing.
            from agent.acp_openai_bridge import completion_to_stream_chunks
            return completion_to_stream_chunks(result)
        return result

    @staticmethod
    def _usage(usage, context_tokens=None):
        if not isinstance(usage, dict):
            return None
        values = [usage.get(key) for key in ('inputTokens', 'outputTokens', 'totalTokens')]
        if any(type(value) is not int or value < 0 for value in values):
            return None
        prompt, completion, total = values
        if not total or total != prompt + completion:
            return None
        cached = usage.get('cachedReadTokens')
        if cached is not None and (type(cached) is not int or cached < 0 or cached > prompt):
            return None
        return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total,
                               prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
                               hermes_context_tokens=context_tokens)
