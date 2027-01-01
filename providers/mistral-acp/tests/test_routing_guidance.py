import tempfile
import unittest
from pathlib import Path
from vibe_bridge.container_runner import prepare_vibe_home

class RoutingGuidanceTests(unittest.TestCase):
    def test_guidance_includes_new_hermes_tool_without_hardcoded_route(self):
        text=self.prompt(['terminal','mystery_camera'])
        self.assertIn('tools.mcp_hermes.terminal',text)
        self.assertIn('tools.mcp_hermes.mystery_camera',text)
        self.assertIn('command',text.lower())
        self.assertNotIn('tools.mcp_hermes.patch',text)

    def prompt(self, tools):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); identity=root/'identity';identity.write_text('Original system identity',encoding='utf-8')
            home=root/'home';home.mkdir()
            prepare_vibe_home(home,tools,system_prompt_file=identity)
            return (home/'prompts/hermes.md').read_text(encoding='utf-8')

    def test_scoped_discovery(self):
        text=self.prompt(['hermes_read_file'])
        self.assertIn('"connectors":["mcp_hermes"]',text)
        self.assertIn('best_match',text)
        self.assertIn('details',text)

    def test_no_vibe_attribution(self):
        import tomllib
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)
            prepare_vibe_home(home,[])
            self.assertIs(tomllib.loads((home/'config.toml').read_text()).get('include_commit_signature'),False)

    def test_lists_available_hermes_tools_without_native_mapping(self):
        text=self.prompt(['hermes_read_file','write_file','patch','terminal','search_files','web_extract','web_search','skill_view'])
        self.assertTrue(text.startswith('Original system identity'))
        for external in ['hermes_read_file','write_file','patch','terminal','search_files','web_extract','web_search','skill_view']:
            self.assertIn(f'tools.mcp_hermes.{external}',text)
        self.assertIn('async function main()',text)
        self.assertIn('search_tool_functions',text)

    def test_denied_native_call_can_recover_without_asserting_unavailable_tools(self):
        text=self.prompt(['hermes_read_file'])
        self.assertIn('denied',text.lower())
        self.assertIn('tools.mcp_hermes.hermes_read_file',text)
        self.assertNotIn('tools.mcp_hermes.terminal',text)
        self.assertNotIn('tools.mcp_hermes.patch',text)

    def test_native_recovery_is_internal_not_user_progress(self):
        for tools in (['terminal'], ['hermes_read_file']):
            with self.subTest(tools=tools):
                text=self.prompt(tools)
                self.assertIn('recover silently',text)
                self.assertIn('progress updates and final answers',text)
                self.assertIn('actual blocker, required approval, or uncertain effects',text)
                self.assertIn('Never bypass a Hermes denial',text)

    def test_absent_tools_do_not_gain_implicit_route(self):
        self.assertEqual(self.prompt([]),'Original system identity')
