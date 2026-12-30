import unittest
from unittest.mock import patch


class TestCLI(unittest.TestCase):
    def test_provider(self):
        import providers
        from mistral_cli import register

        p = register()
        self.assertIs(providers.get_provider_profile("mistral-cli"), p)
        with patch.object(
            type(p), "resolve_api_key_secret", return_value=("local-test", "test")
        ):
            with patch("mistral_cli.profile.load_settings", return_value={}):
                client = p.create_client()
            self.assertTrue(callable(client.chat.completions.create))
            self.assertFalse(hasattr(client, "agent"))
