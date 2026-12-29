"""A peer withdrawing its MCP wait must not cancel a Hermes-owned operation."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from vibe_bridge.broker import Bridge, BridgeError
from vibe_bridge.context_handoff import BoundContext, prepare_context
from vibe_bridge.provider_profile import VibeBridgeProfile
from vibe_bridge.completion_driver import DriverError


class WaitRecovery(unittest.TestCase):
    strict = True
    safe = True
    replay = False

    def setUp(self):
        self.brokers = []
        self.history = []
        self.tools = [{'type':'function','function':{'name':'clock'}}]
        self.rows = [{'role':'system','content':'test'}, {'role':'user','content':'time'}]
        case = self

        @contextmanager
        def services(tools, **kwargs):
            broker = Bridge(['clock'])
            case.brokers.append(broker)

            class Session:
                strict = case.strict
                def retire_tool_wait(self, sid):
                    if hasattr(case, 'retiring'):
                        case.retiring.set()
                        if not case.release.wait(5):
                            return False
                    return case.safe

                def prompt(self, sid, text, *, timeout):
                    if text.startswith('Continue from the imported') and not case.replay:
                        return 'continued', 'end_turn'
                    broker.call('clock', {}, timeout=4, session='mcp', request_id=1)
                    return 'old', 'end_turn'

            @contextmanager
            def launch(messages, model):
                case.history.append(messages)
                context = prepare_context(messages)
                session = Session()
                yield SimpleNamespace(session=session, sid='s', guard=BoundContext(context, session, 's'),
                                      recovery_prompt=context.recovery_prompt,
                                      recovered_tool_calls=context.recovered_tool_calls)
            try:
                yield SimpleNamespace(broker=broker, session_factory=launch)
            finally:
                broker.close()

        profile = VibeBridgeProfile(name='mistral-acp', base_url='https://vibe-bridge.invalid/v1', strict_client=True)
        with patch.object(VibeBridgeProfile, 'resolve_api_key_secret', return_value=('synthetic','test')), \
                patch('vibe_bridge.provider_profile.load_settings', return_value={'vibe':'v','python':'p'}):
            self.client = profile.create_client()
        self.enterContext(patch('vibe_bridge.clean_no_tool.turn_services', side_effect=services))
        self.addCleanup(self.client.cancel)

    def create(self):
        return self.client.create(model='m', messages=self.rows, tools=self.tools)

    def handoff(self):
        call = self.create().choices[0].message.tool_calls[0]
        self.client.close()
        self.rows = self.rows + [
            {'role':'assistant','content':None,'tool_calls':[
                {'id':call.id,'type':'function','function':vars(call.function)}]},
            {'role':'tool','tool_call_id':call.id,'content':'noon'}]

    def park(self, seconds=60, reason='caller cancelled'):
        self.handoff()
        with patch('vibe_bridge.broker.time') as clock:
            clock.monotonic.return_value = time.monotonic() + seconds
            self.assertTrue(self.brokers[0].cancel('mcp', 1, reason=reason))

    def test_peer_withdrawal_resumes_once(self):
        self.park()
        self.assertIsNotNone(self.client._turn)
        with self.assertRaisesRegex(BridgeError, 'closed'):
            self.brokers[0].call('clock', {}, timeout=.01)
        self.assertEqual(self.create().choices[0].message.content, 'continued')
        self.assertEqual(self.history, [self.rows[:2], self.rows])

    def test_withdraw_active_with_queued_sibling(self):
        self.handoff()
        broker = self.brokers[0]
        with ThreadPoolExecutor(1) as pool:
            queued = pool.submit(broker.call, 'clock', {'other':1}, timeout=3,
                                 session='mcp', request_id=2)
            # Dequeued, but not bound for dispatch to Hermes.
            sibling = broker.next_call(timeout=1)
            self.assertTrue(broker.cancel('mcp', 1))
            self.assertFalse(broker.on_cancel(sibling.id, self.fail))
            with self.assertRaises(BridgeError):
                queued.result(timeout=1)
        self.assertEqual(self.create().choices[0].message.content, 'continued')
        self.assertEqual(self.history, [self.rows[:2], self.rows])

    def test_permissive(self):
        self.strict = False
        self.test_peer_withdrawal_resumes_once()

    def test_early_peer_cancel_without_reason(self):
        self.park(1, None)
        self.assertEqual(self.create().choices[0].message.content, 'continued')

    def test_late_peer_cancel_is_not_host_stop(self):
        self.park(300, 'user requested stop')
        self.assertEqual(self.create().choices[0].message.content, 'continued')

    def test_host_cancel_first(self):
        self.handoff()
        self.client.cancel()
        self.assertFalse(self.brokers[0].cancel('mcp', 1))
        with self.assertRaises(DriverError):
            self.create()
        self.assertEqual(len(self.history), 1)

    def test_host_cancel_while_peer_retires(self):
        self.handoff()
        self.retiring = threading.Event()
        self.release = threading.Event()
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self.brokers[0].cancel, 'mcp', 1)
            try:
                self.assertTrue(self.retiring.wait(2))
                self.client.cancel()
            finally:
                self.release.set()
            self.assertTrue(pending.result(timeout=3))
        with self.assertRaises(DriverError):
            self.create()
        self.assertEqual(len(self.history), 1)

    def test_agent_interrupted_before_reimport(self):
        self.park(3)
        self.client._turn.agent._interrupt_requested = True
        with self.assertRaises(DriverError) as caught:
            self.create()
        self.assertEqual(caught.exception.acp_failure, 'cancelled')
        self.assertEqual(len(self.history), 1)

    def test_host_abort_revokes_detached_call(self):
        self.handoff()
        broker = self.brokers[0]
        call_id, = broker._pending
        self.assertTrue(broker.cancel('mcp', 1, reason='caller cancelled'))
        self.assertTrue(broker.cancel_call(call_id))
        self.assertIsNone(self.client._turn)
        with self.assertRaises(DriverError):
            self.create()

    def test_unsafe_peer(self):
        self.safe = False
        self.park()
        self.assertIsNotNone(self.client._turn)
        with self.assertRaises(DriverError) as raised:
            self.create()
        self.assertEqual(raised.exception.acp_failure, 'prompt_uncertain')
        from vibe_bridge.provider_profile import classify_acp_error
        self.assertFalse(classify_acp_error(raised.exception)['should_fallback'])
        self.assertEqual(len(self.history), 1)

    def test_reconciled_peer_failure_switches_without_retry(self):
        from vibe_bridge.acp_session import ACPSession
        from vibe_bridge.provider_profile import register
        from agent.error_classifier import classify_api_error
        session = SimpleNamespace(_lock=threading.Lock(), _closed=False, strict=True,
            _unusable_sessions=set(), close=lambda: None,
            _turn_tools={'s': {'a': 'denial_echo', 'b': 'bridge'}})
        self.safe = ACPSession.retire_tool_wait(session, 's')
        self.park()
        with self.assertRaises(DriverError) as raised:
            self.create()
        verdict = classify_api_error(raised.exception, provider=register().name, model='m')
        self.assertTrue(verdict.should_fallback)
        self.assertFalse(verdict.retryable)
        self.assertEqual(len(self.history), 1)

    def test_cancelled_during_wait(self):
        self.park()
        self.client.cancel()
        with self.assertRaises(DriverError) as raised:
            self.create()
        self.assertEqual(raised.exception.acp_failure, 'cancelled')
        self.assertEqual(len(self.history), 1)

    def test_wrong_arguments(self):
        self.park()
        self.rows[-2]['tool_calls'][0]['function']['arguments'] = '{"other":1}'
        with self.assertRaises(DriverError):
            self.create()
        self.assertEqual(len(self.history), 1)

    def test_old_tool_deadline_still_applies(self):
        self.park()
        now = time.monotonic()
        with patch('vibe_bridge.completion_driver.time') as clock:
            clock.monotonic.return_value = now + 1900
            with self.assertRaisesRegex(DriverError, 'tool turn timed out'):
                self.create()
        self.assertEqual(len(self.history), 1)

    def test_explicit_cancel_does_not_block_new_user_turn(self):
        self.park()
        self.client.cancel()
        self.rows = self.rows[:1] + [{'role':'user','content':'new request'}]
        self.assertEqual(self.create().choices[0].finish_reason, 'tool_calls')

    def test_session_retirement_checks_other_effects(self):
        import threading
        from unittest.mock import Mock
        from vibe_bridge.acp_session import ACPSession
        for state in ('native', 'unknown', 'denial_echo', 'read_failed', 'preflight_refused'):
            with self.subTest(state=state):
                session = SimpleNamespace(_lock=threading.Lock(), _closed=False, strict=True,
                    _unusable_sessions=set(), close=Mock(),
                    _turn_tools={'s': {'a': state, 'b': 'bridge'}})
                safe = ACPSession.retire_tool_wait(session, 's')
                from vibe_bridge.broker import FALLBACK_ONLY
                self.assertIs(safe, FALLBACK_ONLY if state == 'denial_echo' else state in ('read_failed', 'preflight_refused'))
                self.assertEqual(session.close.called, bool(safe))
                self.assertEqual('s' in session._unusable_sessions, bool(safe))

    def test_missing_result(self):
        self.park()
        self.rows[-1]['tool_call_id'] = 'wrong'
        with self.assertRaises(DriverError):
            self.create()
        self.assertEqual(len(self.history), 1)

    def test_replay_not_handed_off(self):
        self.park()
        self.replay = True
        with self.assertRaises(DriverError) as error:
            self.create()
        self.assertEqual(error.exception.acp_failure, 'replay_blocked')
        self.assertEqual(len(self.history), 2)
