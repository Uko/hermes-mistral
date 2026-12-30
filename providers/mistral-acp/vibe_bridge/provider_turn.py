"""Turn-scoped Hermes completion client; tool execution remains in Hermes."""
from contextlib import ExitStack
import copy
import inspect
import threading
import logging
import time
from vibe_bridge.completion_driver import DriverError, ResumeCompletedTool
from types import SimpleNamespace
from vibe_bridge.lazy_driver import LazyContextDriver
from vibe_bridge.policy import checked_policy, UnsupportedVibe
from vibe_bridge.timeout_policy import TurnTimeouts


def _iteration_summary(messages):
    # Relay's call_role is not a chat-completions parameter. Match only the
    # exact final Hermes nudge. This can remove capabilities, never grant them.
    if not (isinstance(messages, list) and messages and isinstance(messages[-1], dict)
            and messages[-1].get('role') == 'user'):
        return False
    try:
        from session_rules.turns import MAX_ITERATIONS_SUMMARY_REQUEST
    except ImportError:
        return False
    return messages[-1].get('content') == MAX_ITERATIONS_SUMMARY_REQUEST


def normalize_tools(tools):
    if tools is None:
        return []
    if not isinstance(tools,list):
        raise ValueError('tool definitions must be a list')
    normalized=[]
    for entry in tools:
        if not isinstance(entry,dict) or entry.get('type')!='function' or not isinstance(entry.get('function'),dict):
            raise ValueError('unsupported Hermes tool definition')
        function=entry['function']
        name=function.get('name')
        description=function.get('description','')
        parameters=function.get('parameters',{'type':'object','properties':{}})
        if not isinstance(description,str) or not isinstance(parameters,dict) or parameters.get('type')!='object':
            raise ValueError('unsupported function schema')
        normalized.append({'name':name,'description':description,'inputSchema':copy.deepcopy(parameters)})
    try:
        checked_policy('3.2.9',bridge_tools=[entry['name'] for entry in normalized])
    except UnsupportedVibe as exc:
        raise ValueError('invalid or ambiguous Hermes tool names') from exc
    return normalized


def normalize_timeouts(timeouts):
    return timeouts if timeouts is not None else TurnTimeouts()


def supports_keyword(factory, name):
    """Inspect the call contract without executing or masking factory errors."""
    try:
        parameters = inspect.signature(factory).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(parameter.kind == inspect.Parameter.VAR_KEYWORD
               or parameter.name == name and parameter.kind in (
                   inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
               for parameter in parameters)


class ProviderTurn:
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True
    def __init__(self, agent, *, services_factory, timeouts=None):
        self.agent=agent
        self.services_factory=services_factory
        self._timeouts=normalize_timeouts(timeouts)
        self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self._stack=ExitStack()
        self._driver=None
        self._tools=None
        self._create_lock=threading.Lock()
        self._closed=False
        self._deadline=None
        self._host_stop = threading.Event()

    def mark_cancelled(self):
        # Publish before teardown, which may block waiting for the ACP process.
        self._host_stop.set()

    def _check_owner(self):
        if (self._host_stop.is_set() or self._closed
                or getattr(self.agent, '_interrupt_requested', False) is True):
            self.mark_cancelled()
            raise DriverError('turn cancelled')

    def create(self, **kwargs):
        if not self._create_lock.acquire(blocking=False):
            raise RuntimeError('concurrent completion on one turn')
        try:
            if self._closed:
                raise RuntimeError('provider turn is closed')
            if _iteration_summary(kwargs.get('messages')):
                self._check_owner()
                if self._driver is not None:
                    self._deadline = self._driver.retire_for_summary(kwargs['model'], kwargs['messages'])
                    self._driver.shutdown()
                    self._stack.close()
                    self._driver = None
                for key in ('tools', 'tool_choice', 'parallel_tool_calls'):
                    kwargs.pop(key, None)
            tools=normalize_tools(kwargs.get('tools'))
            if self._driver is not None and tools != self._tools:
                raise ValueError('tools changed during the active Vibe turn')
            while True:
                self._check_owner()
                if self._driver is None:
                    if supports_keyword(self.services_factory, 'timeouts'):
                        services=self._stack.enter_context(self.services_factory(tools, timeouts=self._timeouts))
                    else:
                        services=self._stack.enter_context(self.services_factory(tools))
                    if self._closed:
                        self._stack.close()
                        raise DriverError('turn cancelled')
                    self._tools=tools
                    self._driver=LazyContextDriver(services.broker,services.session_factory,
                        interrupt_owner=lambda:self.agent.interrupt(hard_cancel=True),timeouts=self._timeouts)
                    if self._deadline is not None:
                        self._driver.turn_deadline = self._deadline
                try:
                    result = self._driver.create(**kwargs)
                    self._check_owner()
                    return result
                except ResumeCompletedTool as resume:
                    self._check_owner()
                    if self._deadline is None:
                        self._deadline = resume.deadline
                    self._driver.shutdown()
                    self._stack.close()
                    self._driver = None
                    if time.monotonic() >= self._deadline:
                        raise DriverError('Vibe turn timed out')
                    logging.getLogger('vibe_bridge.acp_session').warning(
                        'ACP recovery action=reimport_result reason=peer_withdrew_wait')
        except Exception as exc:
            from vibe_bridge.acp_session import ACPTransportError
            # Once a prompt worker exists, even a lost first byte is ambiguous.
            # A parked tool resume belongs to that same prompt.
            if self._closed or self._host_stop.is_set():
                exc.acp_failure = 'cancelled'
            elif not hasattr(exc, 'acp_failure'):
                if self._driver is not None and self._driver.prompt_started:
                    exc.acp_failure = 'prompt_uncertain'
                elif isinstance(exc, ACPTransportError):
                    exc.acp_failure = 'setup_transport'
                else:
                    exc.acp_failure = 'setup'
            raise
        finally:
            self._create_lock.release()
    def close(self):
        """Hermes per-request cleanup must not close the turn's parked tool."""
    def shutdown(self):
        self.mark_cancelled()
        if not self._closed:
            self._closed=True
            try:
                if self._driver is not None: self._driver.shutdown()
            finally:
                self._stack.close()
