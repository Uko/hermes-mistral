"""Request cleanup must not cancel a conversation's parked Vibe turn."""
import unittest

from vibe_bridge.clean_no_tool import CleanNoToolClient


class _Turn:
    def __init__(self):
        self.shutdown_calls = 0

    def shutdown(self):
        self.shutdown_calls += 1


class RequestCleanupTests(unittest.TestCase):
    def setUp(self):
        self.client = CleanNoToolClient(
            'synthetic', {'vibe': '/vibe', 'python': '/python'})
        self.turn = _Turn()
        self.client._turn = self.turn

    def test_request_close_does_not_shutdown_parked_turn(self):
        self.client.close()
        self.assertIs(self.client._turn, self.turn)
        self.assertEqual(self.turn.shutdown_calls, 0)

    def test_request_close_is_idempotent(self):
        self.client.close()
        self.client.close()
        self.assertIs(self.client._turn, self.turn)
        self.assertEqual(self.turn.shutdown_calls, 0)

    def test_parked_turn_remains_usable_after_request_close(self):
        self.turn.create = lambda **kwargs: _Result('tool_calls')
        self.client.close()
        result = self.client.create(model='m', messages=[])
        self.assertEqual(result.choices[0].finish_reason, 'tool_calls')
        self.assertIs(self.client._turn, self.turn)
        self.assertEqual(self.turn.shutdown_calls, 0)

    def test_explicit_cancel_still_shuts_down_turn(self):
        self.client.cancel()
        self.assertIsNone(self.client._turn)
        self.assertEqual(self.turn.shutdown_calls, 1)

    def test_explicit_cancel_is_idempotent(self):
        self.client.cancel()
        self.client.cancel()
        self.assertIsNone(self.client._turn)
        self.assertEqual(self.turn.shutdown_calls, 1)

    def test_cancel_after_request_close_still_shuts_down_turn(self):
        self.client.close()
        self.client.cancel()
        self.assertIsNone(self.client._turn)
        self.assertEqual(self.turn.shutdown_calls, 1)


class _Result:
    def __init__(self, finish_reason):
        self.choices = [type('Choice', (), {'finish_reason': finish_reason})()]


class RequestCloseSelectionTests(unittest.TestCase):
    def test_real_runtime_close_preserves_selected_client_turn(self):
        import inspect
        import providers
        from agent.agent_runtime_helpers import _provider_supplied_client
        from vibe_bridge.provider_profile import VibeBridgeProfile

        profile = VibeBridgeProfile(
            name='mistral-vibe-bridge',
            base_url='https://vibe-bridge.invalid/v1',
            strict_client=True,
        )
        agent = type('Agent', (), {'provider': 'mistral-vibe-bridge'})()
        settings = {'vibe': '/synthetic/vibe', 'python': '/synthetic/python'}
        from unittest.mock import patch
        with patch.object(providers, 'get_provider_profile', return_value=profile), \
                patch('vibe_bridge.provider_profile.load_settings', return_value=settings):
            client = _provider_supplied_client(agent, {'api_key': 'synthetic'})
            turn = _Turn()
            client._turn = turn
            client.close()
            self.assertIs(client._turn, turn)
            self.assertEqual(turn.shutdown_calls, 0)
            client.cancel()
            self.assertIsNone(client._turn)
            self.assertEqual(turn.shutdown_calls, 1)


if __name__ == '__main__':
    unittest.main()
