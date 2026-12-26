"""Offline contract tests for the /usage hook: billing budget to usage windows."""
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class UsageTests(unittest.TestCase):
    def test_bad_reset_does_not_hide_valid_other_budget(self):
        from vibe_provider import _budget_windows
        data = {'vibe_budget': {'usage_percentage': 25, 'reset_at': 'invalid'},
                'api_budget': {'usage_percentage': 10, 'reset_at': '2026-12-01T00:00:00Z'}}
        self.assertEqual([w.label for w in _budget_windows(data)], ['API monthly'])

    def test_invalid_percentages_and_zero_budget_do_not_claim_availability(self):
        from vibe_provider import _budget_windows
        for value in (True, float('nan'), float('inf'), -1):
            with self.subTest(value=value):
                self.assertEqual(_budget_windows({'vibe_budget': {'usage_percentage': value}}), [])
        self.assertEqual(_budget_windows({'vibe_budget': {'usage_percentage': 0, 'initial_budget': 0}}), [])

    def test_usage_rejects_key_that_differs_from_inference_key(self):
        from unittest.mock import patch
        import httpx
        from vibe_provider import profile, BASE
        seen = []
        def fake(req):
            seen.append(req)
            return httpx.Response(200, json={'vibe_budget': {'usage_percentage': 10}})
        with patch('vibe_provider.dedicated_key', return_value='dedicated'), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(fake)):
            self.assertIsNone(profile.fetch_account_usage(base_url=BASE, api_key='unrelated'))
            self.assertIsNotNone(profile.fetch_account_usage(base_url=BASE, api_key='dedicated'))
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].headers['Authorization'], 'Bearer dedicated')

    def test_naive_reset_is_skipped_without_hiding_other_budget(self):
        from vibe_provider import _budget_windows
        data = {'vibe_budget': {'usage_percentage': 25, 'reset_at': '2026-12-01T00:00:00'},
                'api_budget': {'usage_percentage': 10, 'reset_at': '2026-12-01T00:00:00Z'}}
        self.assertEqual([w.label for w in _budget_windows(data)], ['API monthly'])

    def test_oversized_numbers_do_not_hide_other_budget(self):
        from vibe_provider import _budget_windows
        for field in ('usage_percentage', 'initial_budget'):
            with self.subTest(field=field):
                invalid = {'usage_percentage': 10, field: 10**400}
                data = {'vibe_budget': invalid, 'api_budget': {'usage_percentage': 10}}
                self.assertEqual([w.label for w in _budget_windows(data)], ['API monthly'])

    def test_budgets_map_to_windows_and_skip_malformed(self):
        from vibe_provider import _budget_windows
        data = {'vibe_budget': {'usage_percentage': 7.5, 'reset_at': '2026-12-01T00:00:00Z'},
                'api_budget': {'usage_percentage': 'n/a'}}
        windows = _budget_windows(data)
        self.assertEqual([(w.label, w.used_percent) for w in windows], [('Vibe monthly', 7.5)])
        self.assertEqual(windows[0].reset_at.isoformat(), '2026-12-01T00:00:00+00:00')
        self.assertEqual(_budget_windows(['not', 'a', 'dict']), [])

    def test_fetch_sends_bearer_key_to_fixed_origin_and_fails_open(self):
        from unittest.mock import patch
        import tempfile
        import httpx
        from vibe_provider import profile, BASE
        seen = []
        payload = {'vibe_budget': {'usage_percentage': 10.0, 'reset_at': '2026-12-01T00:00:00Z'}}

        def fake(req):
            seen.append(req)
            return httpx.Response(200, json=payload)

        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {
                'HERMES_HOME': home, 'MISTRAL_VIBE_API_KEY': 'dedicated'}), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(fake)):
            snap = profile.fetch_account_usage(base_url=BASE, api_key='dedicated')
            self.assertIsNotNone(snap)
            self.assertEqual(snap.windows[0].used_percent, 10.0)
            self.assertEqual(str(seen[0].url), BASE + '/billing/budget')
            self.assertEqual(seen[0].headers['Authorization'], 'Bearer dedicated')
            self.assertIsNone(profile.fetch_account_usage(base_url='https://evil.example/v1', api_key='x'))


if __name__ == '__main__':
    unittest.main()
