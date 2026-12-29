"""Experimental one-turn OpenAI-shape adapter: structured broker calls only."""
import hashlib
import json
import logging
import queue
import secrets
import string
import threading
import time
from types import SimpleNamespace
from vibe_bridge.broker import BridgeError, DetachedWait
from vibe_bridge.tool_identity import tool_call_identity
from vibe_bridge.timeout_policy import TurnTimeouts


# Strict fallback requires complete history. Permissive retries can also
# carry an uncertain outcome; both require a sealed, idle broker.
RECONCILED_FAILURES = frozenset({
    'internal_rpc', 'empty_response', 'strict_denial_echo', 'incomplete_stop',
})


class ResumeCompletedTool(Exception):
    """Internal continuation, not a host retry."""

    def __init__(self, deadline):
        super().__init__('completed tool requires a fresh session')
        self.deadline = deadline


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
        self._completed = []
        self._done = False
        self._turn_started = None
        self._model_started = None
        self._tool_started = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def _run(self, text):
        try:
            result = self.session.prompt(self.sid, text, timeout=self._timeouts.turn)
            answer, stop = result
            if stop != 'end_turn' and getattr(self.session, 'strict', True) is False:
                failure = 'cancelled' if stop == 'cancelled' else 'incomplete_stop'
                self._finished.put(('error', (failure, 'terminal', failure)))
            elif stop == 'end_turn' and isinstance(answer, str) and not answer.strip():
                self._finished.put(('error', ('empty_response', 'end_turn', 'no_text')))
            else:
                self._finished.put(('ok', result))
        except Exception as exc:
            from vibe_bridge.acp_session import PromptCancelled, PromptRejected
            failure = ('rejected' if isinstance(exc, PromptRejected) else
                       'cancelled' if isinstance(exc, PromptCancelled) else 'prompt_uncertain')
            # Never forward peer text, arbitrary exception messages or tracebacks.
            from vibe_bridge.acp_session import ACPError, ACPTransportError
            known = (ACPError, ACPTransportError, PromptCancelled, PromptRejected,
                     ValueError, TypeError, KeyError, RuntimeError, OSError, TimeoutError)
            cause = type(exc).__name__ if type(exc) in known else 'other'
            reasons = {'ACP request timed out': 'timeout', 'ACP stream closed': 'eof',
                       'ACP process unavailable': 'disconnect', 'invalid ACP response': 'invalid_reply',
                       'native tool execution or unconfirmed outcome': 'unsafe_tool'}
            reason = 'other'
            if type(exc) in (ACPError, ACPTransportError) and len(exc.args) == 1 and type(exc.args[0]) is str:
                reason = reasons.get(exc.args[0], 'other')
            from vibe_bridge.acp_session import RPCFailure, ReconciledFailure
            if isinstance(exc, ReconciledFailure):
                failure = reason = exc.args[0]
                cause = 'terminal'
            if isinstance(exc, RPCFailure):
                cause, reason = 'RPCFailure', f'code={exc.code}, outcome={exc.outcome}'
                if exc.code == -32800 or exc.outcome == 'cancelled':
                    failure = 'cancelled'
                elif exc.code == -32603 and exc.outcome == 'clean':
                    failure = 'internal_rpc'
            self._finished.put(('error', (failure, cause, reason)))

    def _history_complete(self, messages):
        # Check the actual current-turn suffix, not just the last tool ID.
        if self._recovery_prompt is not None or self._pending is not None:
            return False
        start = len(messages) - 2 * len(self._completed)
        if start < 1 or not isinstance(messages[start - 1], dict) or messages[start - 1].get('role') != 'user':
            return False
        return self._prior_results_match(messages)

    def _prior_results_match(self, messages):
        start = len(messages) - 2 * len(self._completed)
        if start < 1:
            return False
        try:
            for index, (wire, identity, digest) in enumerate(self._completed):
                offset = start + 2 * index
                assistant, result = messages[offset:offset + 2]
                call, = assistant['tool_calls']
                fn = call['function']
                if (assistant['role'] != 'assistant' or call['id'] != wire or call['type'] != 'function'
                        or tool_call_identity(fn['name'], fn['arguments']) != identity
                        or result['role'] != 'tool' or result['tool_call_id'] != wire
                        or hashlib.sha256(result['content'].encode()).digest() != digest):
                    return False
        except (KeyError, TypeError, ValueError, AttributeError):
            return False
        return True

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

    def _stop_if_unregistered(self):
        lookup = getattr(self.session, 'failed_tool', None)
        name = lookup(self.sid) if lookup is not None else None
        if not name:
            name = getattr(self.broker, 'failed_tool', None)
        if isinstance(name, str) and name:
            self._done = True
            self.broker.close()
            error = DriverError('unregistered tool failed')
            error.acp_failure = 'unregistered_tool'
            error.acp_tool = name
            raise error

    def retire_for_summary(self, messages):
        """Do not wake the model with the final result: it could request more tools."""
        self._stop_if_unregistered()
        self._raise_if_expired(include_model=False)
        history = messages[:-1]
        results = [row for row in history if row.get('role') == 'tool'
                   and row.get('tool_call_id') == self._pending_wire]
        calls = [call for row in history if row.get('role') == 'assistant'
                 for call in row.get('tool_calls') or [] if call.get('id') == self._pending_wire]
        if (self._pending is None or len(results) != 1 or len(calls) != 1
                or not isinstance(results[0].get('content'), str)):
            raise DriverError('unverified tool result before summary')
        fn = calls[0]['function']
        if tool_call_identity(fn['name'], fn['arguments']) != self._pending_identity:
            raise DriverError('tool identity changed before summary')
        if not self.broker.seal_for_summary(self._pending):
            self._stop_if_unregistered()
            raise DriverError('unconfirmed handoff before summary')
        self._done = True
        return self._turn_started + self._timeouts.turn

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
            self._stop_if_unregistered()
            self._raise_if_expired(include_model=False)
            matches = [m for m in messages if isinstance(m, dict) and m.get('role') == 'tool'
                       and m.get('tool_call_id') == self._pending_wire]
            if len(matches) != 1 or not isinstance(matches[0].get('content'), str):
                tool_rows = [m for m in messages if isinstance(m, dict) and m.get('role') == 'tool']
                details = f' (tool_rows={len(tool_rows)}, id_matches={len(matches)}, content_types={[type(m.get("content")).__name__ for m in matches]})'
                raise DriverError('missing or ambiguous matching tool result' + details)
            try:
                self.broker.resolve(self._pending, matches[0]['content'])
            except DetachedWait as withdrawn:
                self._raise_if_expired(include_model=False)
                from vibe_bridge.recovery import prepare_recovery
                context = prepare_recovery(messages).context
                if (len(context.recovered_tool_calls) != 1
                        or messages[-1] is not matches[0]
                        or messages[-2]['tool_calls'][0]['id'] != self._pending_wire
                        or tool_call_identity(*context.recovered_tool_calls[0][1:]) != self._pending_identity):
                    raise DriverError('unverified detached tool result')
                self._done = True
                if withdrawn.args:
                    from vibe_bridge.broker import FALLBACK_ONLY
                    error = DriverError('peer withdrew during tool handoff')
                    if withdrawn.args == (FALLBACK_ONLY,) and self._prior_results_match(messages[:-2]):
                        error.acp_failure = 'strict_denial_echo'
                        logging.getLogger('vibe_bridge.acp_session').warning(
                            'ACP recovery action=fallback_allowed failure=strict_denial_echo')
                    else:
                        error.acp_failure = 'prompt_uncertain'
                    raise error from None
                raise ResumeCompletedTool(self._turn_started + self._timeouts.turn) from None
            except BridgeError as exc:
                self._stop_if_unregistered()
                raise DriverError('tool call expired') from exc
            self._completed.append((self._pending_wire, self._pending_identity,
                                    hashlib.sha256(matches[0]['content'].encode()).digest()))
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
            self._stop_if_unregistered()
            if kind is not None:
                self._done = True
                if kind != 'ok':
                    failure, cause, reason = value
                    retry = False
                    permissive = getattr(self.session, 'strict', True) is False
                    if failure in RECONCILED_FAILURES or (permissive and failure == 'prompt_uncertain'):
                        complete = self._history_complete(messages)
                        if not complete:
                            failure = 'prompt_uncertain'
                            reason += ', incomplete_history'
                        # Retry is a host decision, not proof the last attempt was safe.
                        if complete or permissive:
                            if self.broker.seal_if_idle():
                                retry = permissive
                            else:
                                failure = 'prompt_uncertain'
                                reason += ', broker_interrupted_or_busy'
                    error = DriverError(f'ACP prompt failed: {failure} ({cause}, {reason}, '
                                        f'completed_tools={len(self._completed)})')
                    error.acp_failure = failure
                    error.acp_retry = retry
                    if retry:
                        logging.getLogger('vibe_bridge.acp_session').warning(
                            'ACP recovery action=retry_allowed failure=%s reason=%s completed_tools=%d duplicate_risk=%s',
                            failure, reason, len(self._completed), 'true' if failure == 'prompt_uncertain' else 'unknown')
                    raise error
                text, reason = value
                if reason != 'end_turn' or not isinstance(text, str):
                    raise DriverError('ACP prompt stopped without completing')
                return self._completion(model, text, None, stream, usage=getattr(value, 'usage', None),
                                        context_tokens=getattr(value, 'context_tokens', None),
                                        initial_prompt_tokens=self.initial_prompt_tokens)
            remaining = max(0, self._deadline() - time.monotonic())
            try:
                call = self.broker.next_call(timeout=min(.05, remaining))
            except BridgeError:
                continue
            self._stop_if_unregistered()
            if self._interrupt_owner is None:
                self.broker.cancel_call(call.id)
                raise DriverError('tool handoff requires a bound interrupt owner')
            if (call.before_first_result and self._recovered_tool_calls
                    and tool_call_identity(call.name, call.arguments) in self._recovered_tool_calls):
                self._done = True
                error = DriverError('recovered tool call attempted to execute twice')
                if self.broker.reject_replay(call.id):
                    error.acp_failure = 'replay_blocked'
                    logging.getLogger('vibe_bridge.acp_session').warning(
                        'ACP recovery action=fallback_allowed failure=replay_blocked completed_tools=%d',
                        len(self._completed))
                else:
                    self.broker.cancel_call(call.id)
                    error.acp_failure = 'prompt_uncertain'
                raise error
            retire = getattr(self.session, 'retire_tool_wait', None)
            if not self.broker.on_cancel(call.id, self._interrupt_owner,
                                         retire_wait=(lambda: retire(self.sid)) if retire else None):
                continue
            self._pending = call.id
            self._pending_identity = tool_call_identity(call.name, call.arguments)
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
