"""Bridge authentication must match the direct API client's profile-scoped resolution."""
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch


class BridgeDotenvAuthenticationTests(unittest.TestCase):
    def _profile(self):
        from vibe_bridge.provider_profile import VibeBridgeProfile
        return VibeBridgeProfile(
            name='mistral-vibe-bridge', base_url='https://vibe-bridge.invalid/v1',
            strict_client=True,
        )

    def _isolated_home(self, home, dotenv=None, pool=None):
        plugin = home / 'plugins/model-providers/mistral-vibe-bridge'
        shutil.copytree(Path(__file__).resolve().parent.parent / 'plugin/mistral-vibe-bridge', plugin)
        if dotenv is not None:
            (home / '.env').write_text(dotenv)
        if pool is not None:
            (home / 'auth.json').write_text(pool)

    def test_direct_resolver_prefers_profile_dotenv_over_inherited_environment(self):
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            self._isolated_home(home, dotenv='MISTRAL_VIBE_API_KEY=synthetic-dotenv\n')
            with patch.dict(os.environ, {
                'HOME': str(home), 'HERMES_HOME': str(home), 'PATH': '/usr/bin:/bin',
                'MISTRAL_VIBE_API_KEY': 'synthetic-inherited',
            }, clear=True):
                token = set_hermes_home_override(home)
                try:
                    resolved = self._profile().resolve_api_key_secret()
                finally:
                    reset_hermes_home_override(token)

        self.assertEqual(resolved, ('synthetic-dotenv', 'MISTRAL_VIBE_API_KEY'))

    def test_runtime_prefers_profile_dotenv_over_inherited_environment(self):
        from hermes_cli.runtime_provider import resolve_runtime_provider
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            self._isolated_home(home, dotenv='MISTRAL_VIBE_API_KEY=synthetic-dotenv\n')
            with patch.dict(os.environ, {
                'HOME': str(home), 'HERMES_HOME': str(home), 'PATH': '/usr/bin:/bin',
                'MISTRAL_VIBE_API_KEY': 'synthetic-inherited',
            }, clear=True):
                token = set_hermes_home_override(home)
                try:
                    runtime = resolve_runtime_provider(
                        requested='mistral-vibe-bridge', target_model='mistral-large-4-0',
                    )
                finally:
                    reset_hermes_home_override(token)

        self.assertEqual(runtime['api_key'], 'synthetic-dotenv')
        self.assertEqual(runtime['provider'], 'mistral-vibe-bridge')

    def test_create_client_reads_real_profile_dotenv_without_forwarded_key(self):
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        from vibe_bridge.clean_no_tool import CleanNoToolClient

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            self._isolated_home(home, dotenv='MISTRAL_VIBE_API_KEY=synthetic-dotenv\n')
            with patch.dict(os.environ, {
                'HOME': str(home), 'HERMES_HOME': str(home), 'PATH': '/usr/bin:/bin',
                'MISTRAL_VIBE_API_KEY': 'synthetic-inherited',
            }, clear=True):
                token = set_hermes_home_override(home)
                try:
                    with patch('vibe_bridge.provider_profile.load_settings', return_value={'vibe': '/v', 'python': '/p'}):
                        client = self._profile().create_client()
                finally:
                    reset_hermes_home_override(token)

        self.assertIsInstance(client, CleanNoToolClient)
        self.assertEqual(client._key, 'synthetic-dotenv')
        client.close()

    def test_create_client_prefers_current_profile_dotenv_over_stale_forwarded_key(self):
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        from vibe_bridge.clean_no_tool import CleanNoToolClient

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            self._isolated_home(home, dotenv='MISTRAL_VIBE_API_KEY=synthetic-fresh-dotenv\n')
            with patch.dict(os.environ, {
                'HOME': str(home), 'HERMES_HOME': str(home), 'PATH': '/usr/bin:/bin',
                'MISTRAL_VIBE_API_KEY': 'synthetic-stale-inherited',
            }, clear=True):
                token = set_hermes_home_override(home)
                try:
                    with patch('vibe_bridge.provider_profile.load_settings', return_value={'vibe': '/v', 'python': '/p'}):
                        client = self._profile().create_client(api_key='synthetic-stale-forwarded')
                finally:
                    reset_hermes_home_override(token)

        self.assertIsInstance(client, CleanNoToolClient)
        self.assertEqual(client._key, 'synthetic-fresh-dotenv')
        client.close()

    def test_create_client_resolves_dotenv_when_forwarded_key_is_missing(self):
        from vibe_bridge.clean_no_tool import CleanNoToolClient

        profile = self._profile()
        with patch('hermes_cli.config.get_env_value_prefer_dotenv', return_value='synthetic-dotenv') as read, \
                patch('hermes_cli.auth.read_credential_pool') as pool, \
                patch('vibe_bridge.provider_profile.load_settings', return_value={'vibe': '/v', 'python': '/p'}), \
                patch('hermes_constants.get_hermes_home', return_value=Path('/synthetic-home')):
            client = profile.create_client()

        self.assertIsInstance(client, CleanNoToolClient)
        self.assertEqual(client._key, 'synthetic-dotenv')
        read.assert_called_once_with('MISTRAL_VIBE_API_KEY')
        pool.assert_not_called()
        client.close()

    def test_api_pool_fallback_matches_direct_client(self):
        from hermes_cli.auth import read_credential_pool

        profile = self._profile()
        row = {'auth_type': 'api_key', 'access_token': 'synthetic-api-pool'}
        with patch('hermes_cli.config.get_env_value_prefer_dotenv', return_value=None), \
                patch('hermes_cli.auth.read_credential_pool', return_value=[row]) as pool:
            resolved = profile.resolve_api_key_secret()

        self.assertEqual(resolved, ('synthetic-api-pool', 'mistral-vibe-pool'))
        pool.assert_called_once_with('mistral-vibe')

    def test_blank_dotenv_falls_back_to_pool(self):
        profile = self._profile()
        row = {'auth_type': 'api_key', 'access_token': 'synthetic-api-pool'}
        with patch('hermes_cli.config.get_env_value_prefer_dotenv', return_value='  \n'), \
                patch('hermes_cli.auth.read_credential_pool', return_value=[row]):
            resolved = profile.resolve_api_key_secret()
        self.assertEqual(resolved[0], 'synthetic-api-pool')


if __name__ == '__main__':
    unittest.main()
