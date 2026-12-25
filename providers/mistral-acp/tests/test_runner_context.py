import tempfile
from pathlib import Path
import unittest
from vibe_bridge.container_runner import prepare_vibe_home

class RunnerContextTests(unittest.TestCase):
    def test_system_prompt_is_installed_in_vibe_native_prompt_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'private'; source.write_text('HERMES-SYSTEM-TEST')
            home=root/'vibe'; home.mkdir()
            prepare_vibe_home(home,['clock'],system_prompt_file=source)
            self.assertTrue((home/'prompts/hermes.md').read_text().startswith('HERMES-SYSTEM-TEST'))
            self.assertIn('tools.mcp_hermes.clock',(home/'prompts/hermes.md').read_text())
            self.assertIn('system_prompt_id = "hermes"',(home/'agents/hermes.toml').read_text())
            self.assertNotIn('system_prompt_id',(home/'config.toml').read_text())

    @unittest.skipUnless(__import__('importlib.util',fromlist=['find_spec']).find_spec('vibe'),'requires pinned Vibe interpreter')
    def test_imports_history_and_returns_session_id(self):
        import asyncio
        from unittest.mock import AsyncMock, patch
        from vibe_bridge.container_runner import bootstrap_history
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'history.json'; path.write_text('[{"role":"user","content":"prior"}]')
            async def run():
                with patch('vibe_bridge.vibe_import.import_history',new_callable=AsyncMock,return_value='synthetic-session') as importer:
                    sid=await bootstrap_history(path,cwd='/tmp/work',save_dir='/tmp/store')
                    self.assertEqual(sid,'synthetic-session')
                    self.assertEqual(importer.call_args.args[0],[{'role':'user','content':'prior'}])
            asyncio.run(run())

    def test_empty_system_prompt_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'empty'; source.write_text('')
            home=root/'vibe'; home.mkdir()
            with self.assertRaises(ValueError): prepare_vibe_home(home,['clock'],system_prompt_file=source)
