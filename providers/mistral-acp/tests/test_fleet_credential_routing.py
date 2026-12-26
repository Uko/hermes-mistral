"""Fleet credential resolution using the approved copied bridge credential."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch


class FleetCredentialRoutingTests(unittest.TestCase):
    def test_bound_secret_scope_wins_over_inherited_environment(self):
        from agent.secret_scope import reset_secret_scope, set_secret_scope
        from hermes_cli.runtime_provider import resolve_runtime_provider
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            plugin = home / 'plugins/model-providers/mistral-acp'
            shutil.copytree(Path(__file__).resolve().parent.parent / 'plugin/mistral-acp', plugin)
            with patch.dict(os.environ, {
                'HOME': str(home),
                'HERMES_HOME': str(home),
                'PATH': '/usr/bin:/bin',
                'MISTRAL_VIBE_API_KEY': 'synthetic-inherited',
            }, clear=True):
                home_token = set_hermes_home_override(home)
                secret_token = set_secret_scope(
                    {'MISTRAL_VIBE_API_KEY': 'synthetic-scoped'}, profile_home=str(home),
                )
                try:
                    runtime = resolve_runtime_provider(
                        requested='mistral-acp', target_model='mistral-large-4-0',
                    )
                finally:
                    reset_secret_scope(secret_token)
                    reset_hermes_home_override(home_token)

            self.assertEqual(runtime['api_key'], 'synthetic-scoped')
            self.assertEqual(runtime['provider'], 'mistral-acp')

    def test_approved_bridge_pool_credential_is_selected_without_replacement(self):
        from hermes_cli.runtime_provider import resolve_runtime_provider
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            plugin = home / 'plugins/model-providers/mistral-acp'
            shutil.copytree(Path(__file__).resolve().parent.parent / 'plugin/mistral-acp', plugin)
            store = home / 'auth.json'
            store.write_text(
                '{"version":1,"credential_pool":{"mistral-acp":'
                '[{"id":"approved-copy","auth_type":"api_key",'
                '"access_token":"synthetic-approved-copy","source":"manual","priority":0}]}}'
            )
            original = json.loads(store.read_text())
            with patch.dict(os.environ, {
                'HOME': str(home), 'HERMES_HOME': str(home), 'PATH': '/usr/bin:/bin',
            }, clear=True):
                token = set_hermes_home_override(home)
                try:
                    runtime = resolve_runtime_provider(
                        requested='mistral-acp', target_model='mistral-large-4-0',
                    )
                finally:
                    reset_hermes_home_override(token)

            self.assertEqual(runtime['api_key'], 'synthetic-approved-copy')
            self.assertEqual(runtime['provider'], 'mistral-acp')
            current_rows = json.loads(store.read_text())['credential_pool']['mistral-acp']
            self.assertEqual(len(current_rows), 1)
            current = current_rows[0]
            original = original['credential_pool']['mistral-acp'][0]
            for field in ('id', 'auth_type', 'access_token', 'source', 'priority'):
                self.assertEqual(current[field], original[field])


if __name__ == '__main__':
    unittest.main()
