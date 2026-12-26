"""RED: independent model, tool and overall-turn budgets reach the live layers."""
import contextlib
import threading
import tempfile
import time
import unittest
from unittest.mock import patch

from vibe_bridge.timeout_policy import TurnTimeouts


class TimeoutPropagationTests(unittest.TestCase):
    def test_provider_turn_passes_policy_to_lazy_driver(self):
        from vibe_bridge.provider_turn import ProviderTurn
        policy = TurnTimeouts(model_idle=11, tool_wait=22, turn=33)
        captured = {}

        class Driver:
            def __init__(self, broker, factory, *, interrupt_owner, timeouts):
                captured['timeouts'] = timeouts

            def create(self, **kwargs):
                return 'ok'

        class Services:
            broker = object()
            session_factory = lambda messages, model: None

        import contextlib
        @contextlib.contextmanager
        def services(tools, *, timeouts):
            captured['factory_policy'] = timeouts
            yield Services()

        agent = type('Agent', (), {'interrupt': lambda self, **kwargs: None})()
        with patch('vibe_bridge.provider_turn.LazyContextDriver', Driver):
            turn = ProviderTurn(agent, services_factory=services, timeouts=policy)
            self.assertEqual(turn.create(model='m', messages=[], tools=[]), 'ok')
        self.assertIs(captured['timeouts'], policy)
        self.assertIs(captured['factory_policy'], policy)

    def test_lazy_driver_passes_policy_to_completion_driver(self):
        import contextlib
        from types import SimpleNamespace
        from vibe_bridge.lazy_driver import LazyContextDriver
        from vibe_bridge.context_handoff import BoundContext, prepare_context
        policy = TurnTimeouts(model_idle=11, tool_wait=22, turn=33)
        captured = {}

        class Driver:
            def __init__(self, broker, session, sid, *, timeouts, **kwargs):
                captured['timeouts'] = timeouts

            def create(self, **kwargs):
                return 'ok'

        @contextlib.contextmanager
        def launch(messages, model):
            session = object()
            context = prepare_context(messages)
            yield SimpleNamespace(session=session, sid='s',
                                  guard=BoundContext(context, session, 's'))

        with patch('vibe_bridge.lazy_driver.CompletionDriver', Driver), \
                patch('agent.model_metadata.estimate_request_tokens_rough', return_value=1):
            driver = LazyContextDriver(object(), launch, interrupt_owner=lambda: None, timeouts=policy)
            self.assertEqual(driver.create(model='m', messages=[
                {'role': 'system', 'content': 'identity'}, {'role': 'user', 'content': 'go'}]), 'ok')
        self.assertIs(captured['timeouts'], policy)

    def test_completion_driver_uses_separate_model_and_tool_deadlines(self):
        from vibe_bridge.completion_driver import CompletionDriver
        policy = TurnTimeouts(model_idle=11, tool_wait=22, turn=33)
        driver = CompletionDriver(object(), object(), 's', timeouts=policy,
                                  interrupt_owner=lambda: None, context_guard=lambda *args: True)
        self.assertIs(driver._timeouts, policy)
        self.assertEqual(driver._timeouts.model_idle, 11)
        self.assertEqual(driver._timeouts.tool_wait, 22)
        self.assertEqual(driver._timeouts.turn, 33)

    def test_services_pass_tool_budget_to_mcp_and_acp_prompt_budget(self):
        from vibe_bridge.provider_services import turn_services
        policy = TurnTimeouts(model_idle=11, tool_wait=22, turn=33)
        captured = {}

        class MCP:
            def __init__(self, broker, tools, *, token, timeout, tool_names):
                captured['tool_timeout'] = timeout
                self.port = 1

            def start(self):
                pass

            def close(self):
                pass

        @contextlib.contextmanager
        def routes(scratch, *, mcp_port):
            yield '/synthetic/routes'

        def session_factory(**kwargs):
            captured['factory'] = kwargs
            @contextlib.contextmanager
            def launch(messages, model):
                yield None
            return launch

        with patch('vibe_bridge.native_catalog.discover_native_tools', return_value=set()), \
                patch('vibe_bridge.provider_services.MCPBridge', MCP), \
                patch('vibe_bridge.provider_services.synchronous_routes', routes), \
                patch('vibe_bridge.provider_services.container_session_factory', session_factory), \
                patch('vibe_bridge.provider_services.shutil.copytree'), \
                patch('vibe_bridge.provider_services.tempfile.TemporaryDirectory') as temporary:
            temporary.return_value.__enter__.return_value = tempfile.mkdtemp()
            with turn_services([], credential_resolver=lambda: 'synthetic', scratch='/tmp',
                               project='/synthetic/project', vibe='/vibe', python='/python',
                               timeouts=policy):
                pass
        self.assertEqual(captured['tool_timeout'], 22)
        self.assertIs(captured['factory']['timeouts'], policy)


class TimeoutBehaviorTests(unittest.TestCase):
    def test_model_idle_expires_without_tool_activity(self):
        from vibe_bridge.broker import Bridge
        from vibe_bridge.completion_driver import CompletionDriver, DriverError
        policy = TurnTimeouts(model_idle=.05, tool_wait=1, turn=2)
        broker = Bridge([])
        self.addCleanup(broker.close)

        class Session:
            def prompt(self, sid, text, *, timeout):
                session.timeouts.append(timeout)
                time.sleep(.2)
                return 'late', 'end_turn'

        session = Session()
        session.timeouts = []
        driver = CompletionDriver(broker, session, 's', timeouts=policy,
                                  interrupt_owner=lambda: None, context_guard=lambda *args: True)
        started = time.monotonic()
        with self.assertRaisesRegex(DriverError, 'model turn timed out'):
            driver.create(model='m', messages=[{'role': 'user', 'content': 'go'}])
        self.assertLess(time.monotonic() - started, .18)
        self.assertEqual(session.timeouts, [policy.turn])

    def test_tool_wait_longer_than_model_idle_can_complete(self):
        from vibe_bridge.broker import Bridge
        from vibe_bridge.completion_driver import CompletionDriver
        policy = TurnTimeouts(model_idle=.1, tool_wait=.3, turn=1)
        broker = Bridge(['clock'])
        self.addCleanup(broker.close)

        class Session:
            def prompt(self, sid, text, *, timeout):
                return broker.call('clock', {}, timeout=timeout), 'end_turn'

        driver = CompletionDriver(broker, Session(), 's', timeouts=policy,
                                  interrupt_owner=lambda: None, context_guard=lambda *args: True)
        first = driver.create(model='m', messages=[{'role': 'user', 'content': 'go'}])
        wire = first.choices[0].message.tool_calls[0].id
        time.sleep(.25)
        second = driver.create(model='m', messages=[
            {'role': 'tool', 'tool_call_id': wire, 'content': 'noon'}])
        self.assertEqual(second.choices[0].message.content, 'noon')

    def test_tool_wait_has_its_own_deadline(self):
        from vibe_bridge.broker import Bridge
        from vibe_bridge.completion_driver import CompletionDriver, DriverError
        policy = TurnTimeouts(model_idle=.03, tool_wait=.05, turn=1)
        broker = Bridge(['clock'])
        self.addCleanup(broker.close)

        class Session:
            def prompt(self, sid, text, *, timeout):
                return broker.call('clock', {}, timeout=timeout), 'end_turn'

        driver = CompletionDriver(broker, Session(), 's', timeouts=policy,
                                  interrupt_owner=lambda: None, context_guard=lambda *args: True)
        first = driver.create(model='m', messages=[{'role': 'user', 'content': 'go'}])
        wire = first.choices[0].message.tool_calls[0].id
        time.sleep(.08)
        with self.assertRaisesRegex(DriverError, 'tool turn timed out'):
            driver.create(model='m', messages=[
                {'role': 'tool', 'tool_call_id': wire, 'content': 'late'}])

    def test_overall_turn_deadline_bounds_model_and_tool_time(self):
        from vibe_bridge.broker import Bridge
        from vibe_bridge.completion_driver import CompletionDriver, DriverError
        policy = TurnTimeouts(model_idle=.2, tool_wait=.2, turn=.2)
        broker = Bridge([])
        self.addCleanup(broker.close)

        class Session:
            def prompt(self, sid, text, *, timeout):
                time.sleep(.2)
                return 'late', 'end_turn'

        driver = CompletionDriver(broker, Session(), 's', timeouts=policy,
                                  interrupt_owner=lambda: None, context_guard=lambda *args: True)
        with self.assertRaisesRegex(DriverError, 'Vibe turn timed out'):
            driver.create(model='m', messages=[{'role': 'user', 'content': 'go'}])


if __name__ == '__main__':
    unittest.main()
