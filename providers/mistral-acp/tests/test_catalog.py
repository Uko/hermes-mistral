import unittest
from unittest.mock import patch
from vibe_bridge.provider_profile import VibeBridgeProfile

class CatalogTests(unittest.TestCase):
    def test_catalog_lists_chat_models_and_context(self):
        profile = VibeBridgeProfile(name='mistral-vibe-bridge', base_url='https://vibe-bridge.invalid/v1')
        data = {'data': [{'id':'mistral-5-0-flash','capabilities':{'completion_chat':True},'max_context_length':262144}, {'id':'embedding','capabilities':{'completion_chat':False},'max_context_length':8192}]}
        with patch.object(profile, 'resolve_api_key_secret', return_value=('synthetic-key','test')), patch('httpx.Client') as client:
            response = client.return_value.__enter__.return_value.get.return_value
            response.json.return_value = data
            self.assertEqual(profile.fetch_models(), ['mistral-5-0-flash'])
            self.assertEqual(profile.get_model_context_length('mistral-5-0-flash'), 262144)
            self.assertIsNone(profile.get_model_context_length('embedding'))
            self.assertEqual(client.return_value.__enter__.return_value.get.call_count, 1)

    def test_failed_or_malformed_catalog_is_unknown_and_no_custom_origin(self):
        profile = VibeBridgeProfile(name='mistral-vibe-bridge', base_url='https://vibe-bridge.invalid/v1')
        with patch.object(profile, 'resolve_api_key_secret', return_value=('synthetic-key','test')), patch('httpx.Client') as client:
            self.assertIsNone(profile.fetch_models(base_url='https://attacker.invalid/v1'))
            client.assert_not_called()
            client.return_value.__enter__.return_value.get.return_value.json.return_value = {'data': [{'id':'x'}]}
            self.assertIsNone(profile.fetch_models())
            self.assertIsNone(profile.get_model_context_length('x'))

    def test_cache_isolated_by_credential(self):
        profile = VibeBridgeProfile(name='mistral-vibe-bridge', base_url='https://vibe-bridge.invalid/v1')
        with patch.object(profile, 'resolve_api_key_secret', side_effect=[('key-a','test'), ('key-b','test')]), patch('httpx.Client') as client:
            response = client.return_value.__enter__.return_value.get.return_value
            response.json.side_effect = [{'data':[{'id':name,'capabilities':{'completion_chat':True}}]} for name in ('a','b')]
            self.assertEqual(profile.fetch_models(), ['a'])
            self.assertEqual(profile.fetch_models(), ['b'])
