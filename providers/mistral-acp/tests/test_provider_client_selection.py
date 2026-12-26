"""Provider client selection through the actual serving-runtime seam."""
import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch


class ProviderClientSelectionTests(unittest.TestCase):
    def test_runtime_selects_the_supported_client_lifecycle(self):
        import providers
        from agent.agent_runtime_helpers import _provider_supplied_client
        from vibe_bridge.clean_no_tool import CleanNoToolClient
        from vibe_bridge.provider_client import ProviderClient
        from vibe_bridge.provider_profile import VibeBridgeProfile

        profile = VibeBridgeProfile(
            name='mistral-vibe-bridge',
            base_url='https://vibe-bridge.invalid/v1',
            strict_client=True,
        )
        agent = SimpleNamespace(provider='mistral-vibe-bridge')
        settings = {'vibe': '/synthetic/vibe', 'python': '/synthetic/python'}
        with patch.object(providers, 'get_provider_profile', return_value=profile), \
                patch('vibe_bridge.provider_profile.load_settings', return_value=settings):
            client = _provider_supplied_client(agent, {'api_key': 'synthetic'})

        agent_bound = 'create_agent_client' in inspect.getsource(_provider_supplied_client)
        if agent_bound:
            self.assertIsInstance(client, ProviderClient)
            self.assertEqual(agent._provider_turn_clients, [client])
            self.assertIs(client, profile.create_agent_client(agent, api_key='synthetic'))
            client.finish_turn()
        else:
            self.assertIsInstance(client, CleanNoToolClient)
            self.assertFalse(hasattr(agent, '_provider_turn_clients'))
            client.close()


if __name__ == '__main__':
    unittest.main()
