import unittest
from vibe_bridge.policy import checked_policy, UnsupportedVibe


class PolicyTests(unittest.TestCase):
    def test_explicit_discovered_native_names_are_disabled_without_blocking_bridge(self):
        policy=checked_policy('3.2.9', bridge_tools=['hermes_read_file','terminal'], native_names={'read_file','bash','web_search'})
        self.assertEqual(policy['disabled_tools'],['bash','read_file','web_search'])
        self.assertEqual(policy['enabled_tools'],['hermes_hermes_read_file','hermes_terminal'])
        self.assertTrue(policy['enable_mcp'])

    def test_exact_version_and_disabled_native_features(self):
        policy = checked_policy('3.2.9')
        self.assertEqual(policy['disabled_tools'], ['*'])
        self.assertFalse(policy['enable_subagents'])
        self.assertFalse(policy['enable_background_processes'])
        self.assertFalse(policy['enable_connectors'])

    def test_exact_bridge_names_form_allowlist_without_wildcard_deny(self):
        policy = checked_policy('3.2.9', bridge_tools=['clock', 'read_file'])
        self.assertEqual(policy['enabled_tools'], ['hermes_clock', 'hermes_read_file'])
        self.assertEqual(policy['disabled_tools'], [])
        self.assertTrue(policy['enable_mcp'])

    def test_invalid_or_ambiguous_bridge_names_fail_closed(self):
        for tools in (['*'], ['bash;'], ['x-y'], ['clock', 'CLOCK'], ['']):
            with self.subTest(tools=tools), self.assertRaises(UnsupportedVibe):
                checked_policy('3.2.9', bridge_tools=tools)

    def test_rejects_unknown_or_compatible_but_unreviewed_versions(self):
        for version in ('3.2.7', '3.2.8', '3.2.9+local', '', '4.0.0'):
            with self.subTest(version=version), self.assertRaises(UnsupportedVibe):
                checked_policy(version)

    def test_no_production_enablement_without_proven_boundary(self):
        with self.assertRaises(UnsupportedVibe):
            checked_policy('3.2.9', for_execution=True)


if __name__ == '__main__':
    unittest.main()
