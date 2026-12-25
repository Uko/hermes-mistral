import sys
import unittest
from pathlib import Path
from vibe_bridge.context_session import open_context_session
from vibe_bridge.context_handoff import ContextError

class ContextSessionTest(unittest.TestCase):
    def test_container_factory_mounts_same_context_it_binds(self):
        from unittest.mock import patch
        from vibe_bridge.context_session import container_session_factory
        server=str(Path(__file__).parent/'fake_acp.py')
        captured=[]
        def fake_argv(**kwargs):
            captured.append(kwargs)
            self.assertEqual(Path(kwargs['system_prompt_file']).read_text(),'identity')
            self.assertEqual(Path(kwargs['history_file']).read_text(),'[]')
            return [sys.executable,server,'with-import']
        rows=[{'role':'system','content':'identity'},{'role':'user','content':'x'}]
        with patch('vibe_bridge.context_session.docker_argv',side_effect=fake_argv):
            factory=container_session_factory(project='/project',vibe='/vibe',python='/python',sockets='/sockets',credential='/credential',tools=[],mcp_servers=[])
            with factory(rows,'synthetic') as bound:
                self.assertTrue(bound.guard(bound.session,bound.sid,rows))
        self.assertEqual(len(captured),1)

    def test_provisions_import_selects_profile_and_binds_exact_context(self):
        rows=[{'role':'system','content':'SYNTHETIC_SYSTEM'},{'role':'user','content':'SYNTHETIC_CURRENT'}]
        server=str(Path(__file__).parent/'fake_acp.py')
        seen=[]
        def command(files):
            seen.append((Path(files.system_path).read_text(),Path(files.history_path).read_text()))
            return [sys.executable,server,'with-import']
        with open_context_session(rows,command_factory=command,cwd='/tmp/work',mcp_servers=[],model='synthetic') as bound:
            self.assertEqual(bound.sid,'imported-session')
            self.assertTrue(bound.guard(bound.session,bound.sid,rows))
            self.assertFalse(bound.guard(bound.session,bound.sid,rows))
        self.assertEqual(seen,[('SYNTHETIC_SYSTEM','[]')])

    def test_unverified_model_image_history_is_rejected_before_launch(self):
        image={'type':'image_url','image_url':{'url':'data:image/png;base64,YWJj'}}
        rows=[{'role':'system','content':'identity'},{'role':'user','content':[image]}, {'role':'assistant','content':'ok'}, {'role':'user','content':'next'}]
        launched=[]
        with self.assertRaisesRegex(ContextError, 'image'):
            with open_context_session(rows,command_factory=lambda f:(launched.append(True) or [sys.executable,str(Path(__file__).parent/'fake_acp.py'),'with-import']),cwd='/tmp',mcp_servers=[],model='unverified-model'):
                pass
        self.assertEqual(launched,[])

    def test_unverified_model_current_image_is_rejected_before_launch(self):
        image={'type':'image_url','image_url':{'url':'data:image/png;base64,YWJj'}}
        rows=[{'role':'system','content':'identity'}, {'role':'user','content':[image]}]
        launched=[]
        with self.assertRaisesRegex(ContextError, 'image'):
            with open_context_session(rows,command_factory=lambda f:launched.append(True),cwd='/tmp',mcp_servers=[],model='unverified-model'):
                pass
        self.assertEqual(launched,[])

    def test_unverified_model_tool_image_history_is_rejected_before_launch(self):
        image={'type':'image_url','image_url':{'url':'data:image/png;base64,YWJj'}}
        rows=[
            {'role':'system','content':'identity'},
            {'role':'assistant','content':None,'tool_calls':[{'id':'call_A','type':'function','function':{'name':'browser_screenshot','arguments':'{}'}}]},
            {'role':'tool','tool_call_id':'call_A','content':[{'type':'text','text':'screenshot'},image]},
            {'role':'user','content':'next'},
        ]
        launched=[]
        with self.assertRaisesRegex(ContextError, 'image'):
            with open_context_session(rows,command_factory=lambda f:(launched.append(True) or [sys.executable,str(Path(__file__).parent/'fake_acp.py'),'with-import']),cwd='/tmp',mcp_servers=[],model='unverified-model'):
                pass
        self.assertEqual(launched,[])

    def test_rejects_missing_context_before_process_launch(self):
        launched=[]
        with self.assertRaises(ContextError):
            with open_context_session([{'role':'user','content':'x'}],command_factory=lambda f:launched.append(True),cwd='/tmp',mcp_servers=[],model='x'):
                pass
        self.assertEqual(launched,[])
