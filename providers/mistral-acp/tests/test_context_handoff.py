import unittest
from vibe_bridge.context_handoff import prepare_context, ContextError

class ContextHandoffTests(unittest.TestCase):
    def test_context_files_private_and_removed(self):
        import os, stat
        from pathlib import Path
        from vibe_bridge.context_handoff import ContextFiles
        context=prepare_context([{'role':'system','content':'identity'},{'role':'user','content':'hello'}])
        with ContextFiles(context) as files:
            directory=Path(files.system_path).parent
            self.assertEqual(stat.S_IMODE(directory.stat().st_mode),0o700)
            self.assertEqual(stat.S_IMODE(Path(files.system_path).stat().st_mode),0o600)
            self.assertEqual(Path(files.system_path).read_text(),'identity')
            self.assertEqual(Path(files.history_path).read_text(),'[]')
            self.assertNotIn('hello',Path(files.history_path).read_text())
        self.assertFalse(directory.exists())

    def test_preserves_system_history_tool_calls_and_current_user(self):
        messages=[{'role':'system','content':'identity'}, {'role':'user','content':'older'},
                  {'role':'assistant','content':None,'tool_calls':[{'id':'abc','type':'function','function':{'name':'clock','arguments':'{}'}}]},
                  {'role':'tool','tool_call_id':'abc','content':'noon'}, {'role':'assistant','content':'it is noon'},
                  {'role':'user','content':'what next?'}]
        context=prepare_context(messages)
        self.assertEqual(context.system,'identity')
        self.assertEqual(context.history,[
            {'role':'user','content':'older'},
            {'role':'assistant','content':None,'tool_calls':[{'id':'abc','type':'function','function':{'name':'clock','arguments':'{}'}}]},
            {'role':'tool','tool_call_id':'abc','name':'clock','content':'noon'},
            {'role':'assistant','content':'it is noon'},
        ])
        self.assertEqual(context.current_user,'what next?')
        messages[1]['content']='changed'
        self.assertEqual(context.history[0]['content'],'older')

    def test_extra_system_metadata_is_not_silently_dropped(self):
        with self.assertRaises(ContextError):
            prepare_context([{'role':'system','content':'identity','name':'policy'},{'role':'user','content':'hello'}])

    def test_rejects_multimodal_instead_of_silently_discarding(self):
        with self.assertRaises(ContextError):
            prepare_context([{'role':'system','content':'identity'},{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:...'}}]}])

    def test_requires_explicit_system_and_final_user(self):
        with self.assertRaises(ContextError): prepare_context([{'role':'user','content':'hello'}])
        with self.assertRaises(ContextError): prepare_context([{'role':'system','content':'hello'},{'role':'assistant','content':'x'}])
