import sys
import unittest
from pathlib import Path
from vibe_bridge.acp_session import ACPSession, ACPError

# ACP wire messages shaped like Vibe 3.2.7 effect updates.
EVENT_PEER = r'''
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    sid = request['params']['sessionId']
    for event in json.loads(sys.argv[1]):
        print(json.dumps({'jsonrpc':'2.0','method':'session/update',
            'params':{'sessionId':sid,'update':event}}), flush=True)
    print(json.dumps({'jsonrpc':'2.0','id':request['id'],
        'result':{'stopReason':'end_turn'}}), flush=True)
'''

class ACPSessionTests(unittest.TestCase):
    def test_native_tool_completed_fails_prompt(self):
        import json
        events = [
            {'sessionUpdate':'tool_call','toolCallId':'c1','status':'in_progress',
             'title':'read_file','_meta':{'tool_name':'read_file','effect_kind':'file_read'}},
            {'sessionUpdate':'tool_call_update','toolCallId':'c1','status':'completed',
             '_meta':{'tool_name':'read_file','effect_kind':'file_read'},'rawOutput':{'content':'x'}},
        ]
        with ACPSession([sys.executable, '-u', '-c', EVENT_PEER, json.dumps(events)]) as session:
            with self.assertRaisesRegex(ACPError, 'native tool'):
                session.prompt('s', 'hi', timeout=2)

    def test_confirmed_native_denial_can_continue(self):
        import json
        meta = {'tool_name':'read_file','effect_kind':'file_read'}
        events = [
            {'sessionUpdate':'tool_call','toolCallId':'c','status':'in_progress','title':'read_file','_meta':meta},
            {'sessionUpdate':'tool_call_update','toolCallId':'c','status':'failed','_meta':meta,
             'rawOutput':{'error':{'code':'tool_denied','message':'denied'}}},
        ]
        with ACPSession([sys.executable, '-u', '-c', EVENT_PEER, json.dumps(events)]) as session:
            self.assertEqual(session.prompt('s', 'hi', timeout=2), ('', 'end_turn'))

    def test_native_completed_then_denied_remains_failed(self):
        import json
        meta = {'tool_name':'read_file','effect_kind':'file_read'}
        events = [
            {'sessionUpdate':'tool_call','toolCallId':'c','status':'completed','title':'read_file','_meta':meta},
            {'sessionUpdate':'tool_call_update','toolCallId':'c','status':'failed','_meta':meta,'rawOutput':{'code':'tool_denied'}},
        ]
        with ACPSession([sys.executable, '-u', '-c', EVENT_PEER, json.dumps(events)]) as session:
            with self.assertRaisesRegex(ACPError, 'native tool'):
                session.prompt('s', 'hi', timeout=2)

    def test_unconfirmed_native_outcomes_fail_and_taint_only_their_session(self):
        import json
        meta = {'tool_name':'bash','effect_kind':'shell'}
        for terminal in (None, {'status':'failed','rawOutput':{'error':{'code':'command_failed'}}}):
            with self.subTest(terminal=terminal):
                events = [{'sessionUpdate':'tool_call','toolCallId':'c','status':'in_progress',
                           'title':'bash','_meta':meta}]
                if terminal:
                    events.append({'sessionUpdate':'tool_call_update','toolCallId':'c','_meta':meta, **terminal})
                with ACPSession([sys.executable, '-u', '-c', EVENT_PEER, json.dumps(events)]) as session:
                    with self.assertRaisesRegex(ACPError, 'native tool'):
                        session.prompt('s', 'hi', timeout=2)
                    with self.assertRaisesRegex(ACPError, 'cannot be reused'):
                        session.prompt('s', 'again', timeout=2)
                    with self.assertRaisesRegex(ACPError, 'native tool'):
                        session.prompt('other', 'hi', timeout=2)

    def test_mcp_effect_does_not_become_a_tool_authority_or_fail_prompt(self):
        import json
        events = [
            {'sessionUpdate':'tool_call','toolCallId':'c','status':'in_progress',
             'title':'hermes_clock','_meta':{'tool_name':'mcp_hermes.hermes_clock','effect_kind':'tool'}},
            {'sessionUpdate':'tool_call_update','toolCallId':'c','status':'completed',
             '_meta':{'tool_name':'mcp_hermes.hermes_clock','effect_kind':'tool'},'rawOutput':{'result':'ok'}},
        ]
        with ACPSession([sys.executable, '-u', '-c', EVENT_PEER, json.dumps(events)]) as session:
            self.assertEqual(session.prompt('s', 'hi', timeout=2), ('', 'end_turn'))

    def test_bridge_identity_conflict_fails_closed(self):
        import json
        events = [
            {'sessionUpdate':'tool_call','toolCallId':'c','status':'in_progress','title':'tool',
             '_meta':{'tool_name':'mcp_hermes.hermes_clock','effect_kind':'tool'}},
            {'sessionUpdate':'tool_call_update','toolCallId':'c','status':'completed',
             '_meta':{'tool_name':'bash','effect_kind':'shell'}},
        ]
        with ACPSession([sys.executable, '-u', '-c', EVENT_PEER, json.dumps(events)]) as session:
            with self.assertRaisesRegex(ACPError, 'native tool'):
                session.prompt('s', 'hi', timeout=2)

    def test_actual_vibe_search_catalogue_effect_is_allowed(self):
        import json
        events=[{'sessionUpdate':'tool_call','toolCallId':'search','status':'completed',
                 'kind':'other','_meta':{'tool_name':'search_tool_functions','effect_kind':'tool'}}]
        with ACPSession([sys.executable, '-u', '-c', EVENT_PEER, json.dumps(events)]) as session:
            self.assertEqual(session.prompt('s','hi',timeout=2),('', 'end_turn'))

    def test_model_confirmed_and_plain_text_not_tool_calls(self):
        server = str(Path(__file__).parent / 'fake_acp.py')
        with ACPSession([sys.executable, server]) as session:
            session.initialize()
            sid = session.open('/tmp/work', [])
            session.select_model(sid, 'mistral-5-0-flash')
            session.select_option(sid, 'mode', 'auto-approve')
            text, reason = session.prompt(sid, 'hello')
            self.assertEqual(reason, 'end_turn')
            self.assertEqual(text, '<tool_call>not a real tool</tool_call>')

    def test_receive_imported_session_id(self):
        server=str(Path(__file__).parent/'fake_acp.py')
        with ACPSession([sys.executable,server,'with-import']) as session:
            self.assertEqual(session.wait_imported_session(timeout=2),'imported-session')

    def test_resume_then_confirm_hermes_profile(self):
        server=str(Path(__file__).parent/'fake_acp.py')
        with ACPSession([sys.executable,server]) as session:
            session.initialize()
            self.assertEqual(session.load('/tmp/work','imported-session',[]),'imported-session')
            session.select_option('imported-session','agent','hermes')

    def test_client_permission_requests_are_refused(self):
        server = str(Path(__file__).parent / 'fake_acp.py')
        with ACPSession([sys.executable, server]) as session:
            session.initialize()
            sid=session.open('/tmp/work', [])
            text,reason=session.prompt(sid,'permission probe',timeout=5)
            self.assertEqual(text,'permission refused')
            self.assertEqual(reason,'end_turn')

    def test_unresponsive_process_killed_and_reader_stopped(self):
        import signal
        server = str(Path(__file__).parent / 'fake_unresponsive_acp.py')
        session=ACPSession([sys.executable,server])
        try:
            self.assertEqual(session.request('ready',{},timeout=2),{'ready':True})
        finally:
            session.close()
        self.assertEqual(session._proc.returncode,-signal.SIGKILL)
        self.assertFalse(session._reader.is_alive())

    def test_request_error_is_raised(self):
        server = str(Path(__file__).parent / 'fake_acp.py')
        with ACPSession([sys.executable, server]) as session:
            with self.assertRaises(ACPError):
                session.request('unknown', {}, timeout=2)
