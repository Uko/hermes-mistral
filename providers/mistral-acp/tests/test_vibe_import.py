import unittest
from pathlib import Path
try:
    import vibe
except ImportError:
    vibe = None
if vibe is not None:
    from vibe_bridge.vibe_import import to_vibe_history, HistoryError, export_history
    from vibe.core.session.session_interop import export_messages_to_interop_history

@unittest.skipUnless(vibe,'requires pinned Vibe interpreter')
class VibeHistoryConversion(unittest.TestCase):
    def test_user_image_exports_as_image_in_original_user_role(self):
        rows=[{'role':'user','content':[{'type':'text','text':'old'}, {'type':'image_url','image_url':{'url':'data:image/png;base64,YWJj'}}]}]
        out=export_messages_to_interop_history(to_vibe_history(rows),source_root=Path('/'))
        self.assertEqual(out[0]['role'],'user')
        self.assertEqual(out[0]['content'],[{'type':'text','text':'old'}, {'type':'image','data':'YWJj','mimeType':'image/png'}])

    def test_tool_image_exports_as_image_in_original_tool_role(self):
        rows=[
            {'role':'assistant','content':None,'tool_calls':[{'id':'call_A','type':'function','function':{'name':'browser_screenshot','arguments':'{}'}}]},
            {'role':'tool','tool_call_id':'call_A','name':'browser_screenshot','content':[{'type':'text','text':'screenshot'},{'type':'image_url','image_url':{'url':'data:image/png;base64,YWJj'}}]},
        ]
        out=export_history(rows,source_root=Path('/'))
        self.assertEqual(out[1]['role'],'tool')
        self.assertEqual(out[1]['content'],[
            {'type':'text','text':'screenshot'},
            {'type':'image','data':'YWJj','mimeType':'image/png'},
        ])

    def test_preserves_roles_ids_arguments_and_results(self):
        rows=[{'role':'user','content':'old'},
              {'role':'assistant','content':None,'tool_calls':[{'id':'call1','type':'function','function':{'name':'clock','arguments':'{"zone":"UTC"}'}}]},
              {'role':'tool','tool_call_id':'call1','content':'NOON'},
              {'role':'assistant','content':'done'}]
        converted=to_vibe_history(rows)
        out=export_messages_to_interop_history(converted,source_root=Path('/'))
        self.assertEqual([m['role'] for m in out],['user','assistant','tool','assistant'])
        self.assertEqual(out[1]['parts'][0]['id'],'call1')
        self.assertEqual(out[1]['parts'][0]['name'],'clock')
        self.assertEqual(out[1]['parts'][0]['arguments']['raw'],'{"zone":"UTC"}')
        self.assertEqual(out[2]['tool_call_id'],'call1')
        self.assertEqual(out[2]['name'],'clock')
        self.assertEqual(out[2]['content'][0]['text'],'NOON')

    def test_unsupported_fields_and_unmatched_tools_fail_closed(self):
        for history in ([{'role':'user','content':[{'type':'image_url'}]}],
                        [{'role':'assistant','content':'a','reasoning':'secret'}],
                        [{'role':'tool','tool_call_id':'missing','content':'x'}],
                        [{'role':'developer','content':'instructions'}]):
            with self.subTest(history=history), self.assertRaises(HistoryError): to_vibe_history(history)
