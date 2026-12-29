"""Source-level integration checks against the pinned Vibe installation.

These do not create a session, run inference, or prove OS isolation.
"""
import importlib.metadata
import unittest

try:
    from vibe.app_server._runtime import ToolGate, _rust_tool_modes
    from vibe.app_server._unified_permissions import RUST_BUILTIN_TOOL_SOURCES
    from mistralai_vibe_local_harness.session_api.app_server.session.models.configuration import BuiltinsConfig
    HAS_VIBE = True
except ImportError:
    HAS_VIBE = False


@unittest.skipUnless(HAS_VIBE, 'requires pinned Vibe interpreter')
class VibeSourceTests(unittest.TestCase):
    def test_generated_policy_is_accepted_by_vibe_schema(self):
        from vibe_bridge.policy import checked_policy
        from vibe.core.config.vibe_schema import VibeConfigSchema
        from vibe.core.config.harness_files import init_harness_files_manager
        init_harness_files_manager()
        config = VibeConfigSchema.model_validate(checked_policy('3.2.9', bridge_tools=['clock']))
        self.assertEqual(config.enabled_tools, ['hermes_clock'])
        self.assertEqual(config.disabled_tools, [])
        self.assertFalse(config.enable_subagents)
        self.assertFalse(config.enable_background_processes)
        self.assertFalse(config.enable_connectors)

    def test_exact_bridge_policy_matches_real_vibe_mcp_catalog(self):
        from vibe_bridge.policy import checked_policy
        from mistralai_vibe_local_harness.vibe._mcp_naming import build_route_snapshot
        from mistralai_vibe_local_harness.vibe._mcp_models import MCPRemoteToolDescriptor, MCPToolFilter, ResolvedMCPServerConfig
        policy = checked_policy('3.2.9', bridge_tools=['clock'])
        permitted = MCPToolFilter(enabled_globs=tuple(policy['enabled_tools']), disabled_globs=tuple(policy['disabled_tools']))
        def descriptor(name):
            return MCPRemoteToolDescriptor(remote_name=name, input_schema={'type':'object'})
        snapshot = build_route_snapshot(catalog_revision='fixture', sources=(), tool_filter=permitted, resolved=[
            (ResolvedMCPServerConfig(name='hermes', transport='streamable-http'), (descriptor('clock'), descriptor('extra'))),
            (ResolvedMCPServerConfig(name='other', transport='streamable-http'), (descriptor('clock'),)),
        ])
        enabled = {tool.display_name for tool in snapshot.tools if tool.enabled}
        self.assertEqual(enabled, {'hermes_clock'})
        self.assertFalse(permitted.allows('bash'))
        self.assertFalse(permitted.allows('hermes_extra'))

    def test_pinned_vibe_loads_configured_hermes_system_prompt(self):
        import os, subprocess, sys, tempfile
        from pathlib import Path
        from vibe_bridge.container_runner import prepare_vibe_home
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); home=root/'vibe'; home.mkdir()
            prompt=root/'private'; prompt.write_text('Synthetic Hermes system identity.')
            prepare_vibe_home(home,['clock'],system_prompt_file=prompt)
            env=dict(os.environ,VIBE_HOME=str(home),HOME=str(root))
            code=('from vibe.core.config.harness_files import init_harness_files_manager; '
                  'init_harness_files_manager("user", "project"); '
                  'from vibe.core.prompts import load_system_prompt; '
                  'from pathlib import Path; '
                  'import os; '
                  'loaded = load_system_prompt("hermes"); '
                  'assert loaded == (Path(os.environ["VIBE_HOME"])/"prompts/hermes.md").read_text().strip(); '
                  'assert loaded.splitlines()[0] == "Synthetic Hermes system identity."; '
                  'assert "tools.mcp_hermes.clock" in loaded')
            result=subprocess.run([sys.executable,'-c',code],env=env,capture_output=True,text=True,timeout=15)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_pinned_distribution(self):
        self.assertEqual(importlib.metadata.version('mistral-vibe'), '3.2.9')

    def test_empty_vibe_catalog_denies_all_mapped_builtin_modes(self):
        for gate in ToolGate:
            modes = _rust_tool_modes(set(), lambda _: None, lambda _: [], gate=gate)
            self.assertEqual(set(modes), set(RUST_BUILTIN_TOOL_SOURCES))
            self.assertTrue(modes)
            self.assertEqual(set(modes.values()), {'deny'})

    def test_programmatic_calling_is_still_enabled_by_default(self):
        config = BuiltinsConfig(skills=True, subagents=False, background_processes=False)
        self.assertTrue(config.programmatic_enabled)
        self.assertFalse(BuiltinsConfig(skills=True, subagents=False,
                                        background_processes=False,
                                        programmatic_tool_calling=False).programmatic_enabled)


if __name__ == '__main__':
    unittest.main()
