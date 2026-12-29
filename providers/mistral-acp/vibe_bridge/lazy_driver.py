"""Lazily bind the exact first Hermes completion to one Vibe session."""
from contextlib import ExitStack
import threading
import time
from types import SimpleNamespace
from vibe_bridge.completion_driver import CompletionDriver, DriverError
from vibe_bridge.timeout_policy import TurnTimeouts

MISTRAL5_MODELS = ('mistral-5-flash', 'mistral-5-0-flash', 'mistral-5-nano', 'mistral-5-0-nano')
MISTRAL5_LEVELS = ('low', 'high', 'max')

class LazyContextDriver:
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self,broker,session_factory,*,interrupt_owner,timeout=180,timeouts=None):
        if not callable(session_factory) or not callable(interrupt_owner):
            raise ValueError('session factory and interrupt owner are required')
        self._broker=broker
        self._factory=session_factory
        self._interrupt_owner=interrupt_owner
        self._timeouts=timeouts if timeouts is not None else TurnTimeouts.legacy(timeout)
        self._timeout=timeout
        self._stack=ExitStack()
        self._driver=None
        self._model=None
        self._create_lock=threading.Lock()
        self._closed=False
        self.turn_deadline=None
        self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, *, model, messages, stream=False, **kwargs):
        if not self._create_lock.acquire(blocking=False):
            raise DriverError('concurrent completion on same turn')
        try:
            if self._closed:
                raise DriverError('driver is closed')
            if self._driver is not None and model != self._model:
                raise DriverError('model changed within Vibe turn')
            if self._driver is None:
                bound=self._stack.enter_context(self._factory(messages,model))
                # The factory has selected the model. Configure only this session,
                # once, before the first prompt and never on parked tool resumes.
                effort = kwargs.get('reasoning_effort')
                if effort not in (None, 'none'):
                    fallback = MISTRAL5_LEVELS if model in MISTRAL5_MODELS else ()
                    bound.session.select_thinking(bound.sid, effort, fallback=fallback)
                self._model=model
                from agent.model_metadata import estimate_request_tokens_rough
                initial_estimate = estimate_request_tokens_rough(messages, tools=kwargs.get('tools'))
                policy = self._timeouts
                if self.turn_deadline is not None:
                    remaining = self.turn_deadline - time.monotonic()
                    if remaining <= 0:
                        raise DriverError('Vibe turn timed out')
                    policy = TurnTimeouts(min(remaining, policy.model_idle),
                                          min(remaining, policy.tool_wait), remaining)
                if self._closed:
                    self._stack.close()
                    raise DriverError('turn cancelled')
                self._driver=CompletionDriver(self._broker,bound.session,bound.sid,timeouts=policy,
                    interrupt_owner=self._interrupt_owner,context_guard=bound.guard,
                    initial_prompt_tokens=initial_estimate,
                    recovery_prompt=getattr(bound, 'recovery_prompt', None),
                    recovered_tool_calls=getattr(bound, 'recovered_tool_calls', ()))
            return self._driver.create(model=model,messages=messages,stream=stream,**kwargs)
        finally:
            self._create_lock.release()

    @property
    def prompt_started(self):
        return self._driver is not None and self._driver._started

    def retire_for_summary(self, model, messages):
        if model != self._model or not self.prompt_started:
            raise DriverError('summary does not match the active turn')
        return self._driver.retire_for_summary(messages)

    def close(self):
        """A per-request Hermes client close must not kill the parked turn."""

    def shutdown(self):
        """The turn owner explicitly releases the session once the turn ends."""
        if not self._closed:
            self._closed=True
            self._stack.close()
