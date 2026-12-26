"""Fresh-session recovery after a real Hermes request-client replacement."""
import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vibe_bridge.broker import Bridge
from vibe_bridge.context_handoff import BoundContext, prepare_context


ROWS = [{'role': 'system', 'content': 'identity'}, {'role': 'user', 'content': 'use clock'}]
TOOL = {'type': 'function', 'function': {'name': 'clock', 'parameters': {'type': 'object'}}}


class Session:
    def __init__(self, broker):
        self.broker = broker
        self.prompts = []

    def prompt(self, sid, text, *, timeout):
        self.prompts.append((sid, text, timeout))
        if 'Continue from the imported conversation history.' in text:
            # Recovery consumes the recorded tool result; it must not dispatch it.
            return 'continued from recorded result', 'end_turn'
        value = self.broker.call('clock', {}, timeout=timeout)
        return 'clock=' + str(value), 'end_turn'


class FreshSessionRecoveryTests(unittest.TestCase):
    def test_replaced_create_client_recovers_without_repeating_completed_tool(self):
        import providers
        from agent.agent_runtime_helpers import _provider_supplied_client
        from vibe_bridge.provider_profile import VibeBridgeProfile

        brokers, launches, sessions = [], [], []
        settings = {'vibe': '/synthetic/vibe', 'python': '/synthetic/python'}

        @contextlib.contextmanager
        def services(tools, **kwargs):
            broker = Bridge(['clock'])
            brokers.append(broker)
            @contextlib.contextmanager
            def launch(messages, model):
                launches.append(messages)
                session = Session(broker)
                sessions.append(session)
                sid = 's' + str(len(launches))
                context = prepare_context(messages)
                yield SimpleNamespace(session=session, sid=sid,
                                      guard=BoundContext(context, session, sid),
                                      recovery_prompt=context.recovery_prompt,
                                      recovered_tool_calls=context.recovered_tool_calls)
            yield SimpleNamespace(broker=broker, session_factory=launch)

        profile = VibeBridgeProfile(name='mistral-vibe-bridge',
                                    base_url='https://vibe-bridge.invalid/v1', strict_client=True)
        agent = SimpleNamespace(provider='mistral-vibe-bridge', session_id='conversation-A')
        with patch.object(providers, 'get_provider_profile', return_value=profile), \
                patch('vibe_bridge.provider_profile.load_settings', return_value=settings), \
                patch('vibe_bridge.clean_no_tool.turn_services', side_effect=services):
            first = _provider_supplied_client(agent, {'api_key': 'synthetic'})
            # First client is cancelled by the bridge's own request-close path.
            # The replacement must still recover from the durable wire boundary.
            result = first.chat.completions.create(model='m', messages=ROWS, tools=[TOOL])
            call = result.choices[0].message.tool_calls[0]
            self.assertEqual(len(launches), 1)
            first.close()

            second = _provider_supplied_client(agent, {'api_key': 'synthetic'})
            self.assertIsNot(first, second)
            boundary = ROWS + [
                {'role': 'assistant', 'content': None, 'tool_calls': [{
                    'id': call.id, 'type': 'function',
                    'function': {'name': 'clock', 'arguments': call.function.arguments},
                }]},
                {'role': 'tool', 'tool_call_id': call.id, 'content': 'noon'},
            ]
            # The old broker was closed with the old turn. Recovery starts a new
            # broker/session and must not dispatch the recorded clock call again.
            answer = second.chat.completions.create(model='m', messages=boundary, tools=[TOOL])
            second.close()

        self.assertEqual(answer.choices[0].finish_reason, 'stop')
        self.assertEqual(len(launches), 2, 'fresh recovery session expected')
        self.assertEqual(len(sessions[0].prompts), 1)
        self.addCleanup(lambda: [broker.close() for broker in brokers])
        self.assertEqual(len(sessions[1].prompts), 1)
        self.assertEqual(brokers[1]._pending, {}, 'completed tool was dispatched again')
        recovery_prompt = sessions[1].prompts[0][1]
        self.assertIn('Do not repeat', recovery_prompt)
        self.assertNotIn(call.id, recovery_prompt)
        self.assertNotIn('noon', recovery_prompt)


if __name__ == '__main__':
    unittest.main()
