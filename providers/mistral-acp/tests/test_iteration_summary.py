"""Exercise the Hermes summary nudge against a parked ACP handoff, offline."""
from contextlib import contextmanager
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from session_rules.turns import MAX_ITERATIONS_SUMMARY_REQUEST as SUMMARY
from vibe_bridge.broker import Bridge, BridgeError
from vibe_bridge.completion_driver import DriverError
from vibe_bridge.context_handoff import BoundContext, prepare_context
from vibe_bridge.provider_profile import VibeBridgeProfile


class IterationSummary(unittest.TestCase):
    def setUp(self):
        self.sessions = []
        self.rows = [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': 'time?'}]
        self.tools = [{'type': 'function', 'function': {'name': 'clock'}}]
        self.agent = NS(api_key='synthetic', interrupt=self.fail)
        self.enterContext(patch('vibe_bridge.provider_profile.load_settings',
                                return_value={'vibe': 'v', 'python': 'p'}))
        self.enterContext(patch('vibe_bridge.provider_profile.turn_services', self.services))
        profile = VibeBridgeProfile(name='mistral-acp', base_url='https://vibe-bridge.invalid/v1')
        self.client = profile.create_agent_client(self.agent)
        self.addCleanup(self.client.finish_turn)

    @contextmanager
    def services(self, tools, **kwargs):
        broker = Bridge([t['name'] for t in tools])

        @contextmanager
        def launch(rows, model):
            context = prepare_context(rows)
            self.sessions.append((tools, rows, broker))

            def prompt(sid, text, *, timeout):
                if tools:
                    broker.call('clock', {}, timeout=10, session='mcp', request_id=1)
                    return 'continued old task', 'end_turn'
                return 'Observed noon. Report pending.', 'end_turn'

            session = NS(prompt=prompt, retire_tool_wait=lambda sid: getattr(self, 'safe', True))
            yield NS(session=session, sid='s', guard=BoundContext(context, session, 's'))

        try:
            yield NS(broker=broker, session_factory=launch)
        finally:
            broker.close()

    def request(self):
        return self.client.create(model='m', messages=self.rows, tools=self.tools).choices[0]

    def handoff(self):
        call, = self.request().message.tool_calls
        self.client.close()
        self.rows = self.rows + [
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': call.id, 'type': 'function', 'function': vars(call.function)}]},
            {'role': 'tool', 'tool_call_id': call.id, 'content': 'noon'},
        ]

    def test_summary_reimports_result_without_resuming_old_loop(self):
        self.handoff()
        self.rows.append({'role': 'user', 'content': SUMMARY})
        choice = self.request()
        self.assertEqual(choice.message.content, 'Observed noon. Report pending.')
        self.assertEqual(choice.finish_reason, 'stop')
        self.assertFalse(choice.message.tool_calls)
        self.assertEqual(len(self.sessions), 2)
        self.assertEqual(self.sessions[1][:2], ([], self.rows))
        self.assertEqual(self.rows[-2]['content'], 'noon')
        self.assertEqual(len(self.tools), 1)
        with self.assertRaises(BridgeError):
            self.sessions[0][2].call('clock', {}, timeout=.01)

    def test_quoted_nudge_still_allows_tools(self):
        self.rows[-1]['content'] = 'Explain: ' + SUMMARY
        self.assertEqual(self.request().finish_reason, 'tool_calls')

    def test_fresh_summary_is_also_text_only(self):
        self.rows.append({'role': 'user', 'content': SUMMARY})
        self.assertEqual(self.request().finish_reason, 'stop')
        self.assertEqual(self.sessions[0][0], [])

    def test_missing_result_cannot_start_summary(self):
        self.handoff()
        self.rows[-1] = {'role': 'user', 'content': SUMMARY}
        with self.assertRaisesRegex(DriverError, 'unverified tool result'):
            self.request()
        self.assertEqual(len(self.sessions), 1)

    def test_explicit_stop_wins_before_summary(self):
        self.handoff()
        self.agent._interrupt_requested = True
        self.rows.append({'role': 'user', 'content': SUMMARY})
        with self.assertRaisesRegex(DriverError, 'turn cancelled'):
            self.request()
        self.assertEqual(len(self.sessions), 1)

    def test_cancelled_handoff_cannot_start_summary(self):
        self.handoff()
        self.sessions[0][2].close()
        self.rows.append({'role': 'user', 'content': SUMMARY})
        with self.assertRaises(DriverError):
            self.request()
        self.assertEqual(len(self.sessions), 1)

    def test_confirmed_peer_withdrawal_allows_summary(self):
        self.handoff()
        self.assertTrue(self.sessions[0][2].cancel('mcp', 1))
        self.rows.append({'role': 'user', 'content': SUMMARY})
        self.assertEqual(self.request().finish_reason, 'stop')
        self.assertEqual(self.sessions[1][0], [])

    def test_uncertain_withdrawal_stays_blocked(self):
        self.safe = False
        self.handoff()
        self.assertTrue(self.sessions[0][2].cancel('mcp', 1))
        self.rows.append({'role': 'user', 'content': SUMMARY})
        with self.assertRaises(DriverError):
            self.request()
        self.assertEqual(len(self.sessions), 1)

    def test_ambiguous_call_id_stays_blocked(self):
        self.handoff()
        self.rows.insert(-1, self.rows[-2])
        self.rows.append({'role': 'user', 'content': SUMMARY})
        with self.assertRaisesRegex(DriverError, 'unverified tool result'):
            self.request()
        self.assertEqual(len(self.sessions), 1)

    def test_hermes_iteration_limit(self):
        from agent.chat_completion_helpers import handle_max_iterations

        self.handoff()
        agent = self.agent
        agent.provider = 'mistral-acp'
        agent.model = 'm'
        agent.api_mode = 'chat_completions'
        agent._should_sanitize_tool_calls = lambda: False
        agent._image_rejecting_models = set()
        agent._force_ascii_payload = False
        agent.tools = self.tools
        agent.max_iterations = 1
        agent.suppress_status_output = True
        agent._cached_system_prompt = 'system'
        agent.ephemeral_system_prompt = None
        agent.prefill_messages = []
        agent._use_prompt_caching = False
        agent._is_anthropic_oauth = False
        agent._copy_reasoning_content_for_api = lambda src, dst: None
        agent._sanitize_api_messages = agent._drop_thinking_only_and_merge_users = lambda rows: rows
        agent._build_api_kwargs = lambda rows, **kw: dict(model='m', messages=rows, tools=self.tools)
        agent._interruptible_api_call = lambda kwargs: self.client.create(**kwargs)
        agent._get_transport = lambda: NS(normalize_response=lambda result: result.choices[0].message)
        answer = handle_max_iterations(agent, self.rows[1:], 1)
        self.assertEqual(answer, 'Observed noon. Report pending.')
        self.assertEqual(self.sessions[1][1][-2]['content'], 'noon')
