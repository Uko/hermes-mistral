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
    def test_denial_log_keeps_opening_identity_once(self):
        import json
        events = [dict(sessionUpdate='tool_call', toolCallId='a', status='pending',
                       _meta=dict(tool_name='file_system.read_file'), rawInput='PRIVATE'),
                  dict(sessionUpdate='tool_call_update', toolCallId='a', status='failed',
                       rawOutput={'error': {'code': 'tool_denied', 'message': 'PRIVATE'}}),
                  dict(sessionUpdate='agent_message_chunk', content=dict(type='text', text='ok'))]
        with ACPSession([sys.executable, '-u', '-c', EVENT_PEER, json.dumps(events)],
                        native_names=['file_system.read_file']) as peer:
            with self.assertLogs('vibe_bridge.acp_session', level='WARNING') as logs:
                self.assertEqual(peer.prompt('s', 'hi', timeout=3), ('ok', 'end_turn'))
        messages = [line for line in logs.output if 'tool_denied connector=' in line]
        self.assertEqual(len(messages), 1)
        self.assertIn('connector=acp tool=file_system.read_file', messages[0])
        self.assertNotIn('PRIVATE', str(logs.output))

    def test_bare_bridge_lookup(self):
        import json
        from unittest.mock import patch

        bare = dict(sessionUpdate='tool_call', toolCallId='a', status='failed',
                    _meta=dict(tool_name='terminal', effect_kind='tool'),
                    rawOutput={'error': {'code': 'capability_unavailable'}})
        reply = dict(sessionUpdate='agent_message_chunk', content=dict(type='text', text='recovered'))
        calls = [dict(bare, toolCallId=str(i)) for i in range(3)]
        routed = dict(sessionUpdate='tool_call', toolCallId='r', status='completed',
                      _meta=dict(tool_name='mcp_hermes.hermes_terminal', effect_kind='tool'))
        def session(events, native=('bash',), tools=('terminal',)):
            return ACPSession([sys.executable, '-u', '-c', EVENT_PEER, json.dumps(events+[reply])],
                              native_names=native, tools=tools)

        with patch.dict('os.environ', MISTRAL_ACP_STRICT='false'):
            with session(calls+[routed]) as peer:
                self.assertEqual(peer.prompt('s', 'hi', timeout=3), ('recovered', 'end_turn'))
            for events in ([dict(bare, status='completed')], [dict(bare, status='in_progress')],
                           [dict(bare, rawOutput=None)], [dict(bare, rawOutput={'error': {}})],
                           [dict(bare, rawOutput={'error': {'code':'a'}, 'code':'b'})],
                           [dict(bare, _meta=dict(tool_name='terminal', effect_kind='shell'))],
                           [dict(bare, _meta=dict(tool_name='other', effect_kind='tool'))],
                           [bare, bare], [bare, dict(bare, sessionUpdate='tool_call_update')],
                           [dict(bare, status='pending'), dict(bare, sessionUpdate='tool_call_update')],
                           [bare, dict(bare, toolCallId='x', status='completed')]):
                with self.subTest(events=events), session(events) as peer:
                    with self.assertRaisesRegex(ACPError, 'unconfirmed outcome'):
                        peer.prompt('s', 'hi', timeout=3)
            for native in [(), ('terminal',), ('Terminal',)]:
                with self.subTest(native=native), session([bare], native=native) as peer:
                    with self.assertRaisesRegex(ACPError, 'unconfirmed outcome'):
                        peer.prompt('s', 'hi', timeout=3)
        with patch.dict('os.environ', MISTRAL_ACP_STRICT='true'):
            with session(calls+[routed]) as peer:
                self.assertEqual(peer.prompt('s', 'hi', timeout=3), ('recovered', 'end_turn'))
            # A known routing miss must not hide an unrelated failure.
            read = dict(bare, toolCallId='read', _meta=dict(tool_name='read_file', effect_kind='file_read'),
                        rawOutput={'error': {'code': 'io_error'}})
            with session([bare, read, routed], native=('bash', 'read_file')) as peer:
                self.assertEqual(peer.prompt('s', 'hi', timeout=3), ('recovered', 'end_turn'))
            with session([bare, dict(routed, _meta=dict(tool_name='bash', effect_kind='shell'))]) as peer:
                with self.assertRaisesRegex(ACPError, 'unconfirmed outcome'):
                    peer.prompt('s', 'hi', timeout=3)

    def test_skill_preflight_only(self):
        import json
        skill = dict(sessionUpdate='tool_call', toolCallId='a', status='failed',
                     _meta=dict(tool_name='skill', effect_kind='skill'),
                     rawOutput={'error': {'code': 'unknown_skill'}})
        start = dict(skill, status='pending', rawOutput=None)
        fail = dict(skill, sessionUpdate='tool_call_update')
        reply = dict(sessionUpdate='agent_message_chunk', content=dict(type='text', text='recovered'))
        for events, safe in [([skill], True), ([start, fail], True),
                ([dict(skill, rawOutput={'code':'unknown_skill', 'message':'missing'})], True),
                ([dict(skill, rawOutput={'code':'unknown_skill', 'error':{'code':'unknown_skill'}})], False),
                ([dict(skill, rawOutput={'error': {'code': 'invalid_arguments'}})], True),
                ([dict(skill, _meta=dict(tool_name='bash', effect_kind='shell'))], False),
                ([dict(skill, _meta=dict(tool_name='skill', effect_kind='shell'))], False),
                ([dict(start, _meta=dict(tool_name='bash')), fail], False),
                ([dict(skill, rawOutput={'error': {'code': 'skill_read_failed'}})], True),
                ([dict(skill, status='completed')], False), ([skill, fail], False)]:
            with self.subTest(events=events), ACPSession(
                    [sys.executable, '-u', '-c', EVENT_PEER, json.dumps(events+[reply])],
                    native_names=['skill']) as session:
                if safe:
                    self.assertEqual(session.prompt('s', 'hi', timeout=3), ('recovered', 'end_turn'))
                else:
                    with self.assertRaises(ACPError):
                        session.prompt('s', 'hi', timeout=3)

    def test_log_level_controls_trace_not_outcome(self):
        import json
        event = dict(sessionUpdate='tool_call', toolCallId='x', status='failed',
                     _meta=dict(tool_name='bash', effect_kind='shell'),
                     rawOutput={'error': {'code':'skill_read_failed', 'message':'PRIVATE'}})
        for level in ('WARNING', 'DEBUG'):
            with self.subTest(level=level), ACPSession(
                    [sys.executable, '-u', '-c', EVENT_PEER, json.dumps([event])]) as session:
                with self.assertLogs('vibe_bridge.acp_session', level=level) as logs:
                    with self.assertRaises(ACPError):
                        session.prompt('s', 'hi', timeout=3)
                text = ' '.join(logs.output)
                self.assertNotIn('PRIVATE', text)
                self.assertIn('unsafe_tool', text)
                self.assertEqual('call=1' in text, level == 'DEBUG')
                self.assertEqual('error.code=skill_read_failed' in text, level == 'DEBUG')

    def test_failure_trace(self):
        import json
        start = dict(sessionUpdate='tool_call', toolCallId='PRIVATE_ID', status='pending',
                     _meta={'tool_name':'file'}, rawInput={'text':'PRIVATE_INPUT'})
        fail = dict(sessionUpdate='tool_call_update', toolCallId='PRIVATE_ID', status='failed')
        events = [start, dict(fail, rawOutput={'error':{'code':'tool_denied'}}), fail,
                  dict(start, toolCallId='b', _meta={'tool_name':'PRIVATE_NAME'}),
                  dict(fail, toolCallId='b', rawOutput={'code':'PRIVATE_CODE'}),
                  dict(start, toolCallId='c', _meta={'tool_name':'bash'}),
                  dict(fail, toolCallId='c', rawOutput='PRIVATE_OUTPUT')]
        peer = EVENT_PEER.replace('    for event', """    print(json.dumps({'method':'session/request_permission', 'id':22,
        'params':{'sessionId':sid,'toolCall':{'toolCallId':'PRIVATE_ID'}}}),flush=True)
    assert json.loads(sys.stdin.readline())['error']['code']==-32601
    for event""")
        with ACPSession([sys.executable, '-u', '-c', peer, json.dumps(events)]) as session:
            with self.assertLogs('vibe_bridge.acp_session', level='DEBUG') as logs:
                with self.assertRaisesRegex(ACPError, 'native tool'):
                    session.prompt('PRIVATE_SESSION', 'PRIVATE_TEXT', timeout=3)
        text = '\n'.join(logs.output)
        self.assertNotIn('PRIVATE', text)
        for label in ('trace=', 'acp_session:prompt:', 'call=1', 'call=2', 'call=3',
                      'permission_refused', 'native>denied', 'denied>denial_echo',
                      'error.code=tool_denied', 'code=other', 'output=str', 'ms='):
            self.assertIn(label, text)

    def test_rpc_trace_catalogue_and_bounds(self):
        import json
        call = dict(sessionUpdate='tool_call', toolCallId='x', status='pending',
                    _meta={'tool_name':'mcp_hermes.hermes_clock', 'effect_kind':'tool'})
        native = dict(call, toolCallId='y', _meta={'tool_name':'bash'})
        failed = dict(native, sessionUpdate='tool_call_update', status='failed',
                      rawOutput={'error':{'code':'command_failed','message':'PRIVATE'}})
        events = [call, native] + [failed]*10
        peer = EVENT_PEER.replace("'result':{'stopReason':'end_turn'}",
                                  "'error':{'code':-32603,'message':'PRIVATE'}")
        with ACPSession([sys.executable, '-u', '-c', peer, json.dumps(events)],
                        tools=['clock'], native_names=['bash']) as session:
            with self.assertLogs('vibe_bridge.acp_session', level='DEBUG') as logs:
                with self.assertRaises(ACPError):
                    session.prompt('s', 'hi', timeout=3)
        text = '\n'.join(logs.output)
        self.assertNotIn('PRIVATE', text)
        for label in ('RPCFailure:-32603:unsafe_tool', 'acp_session:request:',
                      'route=mcp_hermes.hermes_clock', 'effect=tool', 'route=native:bash',
                      'error.code=command_failed', 'events=12 dropped=3', '#12 ms='):
            self.assertIn(label, text)

    def test_command_boundary(self):
        from unittest.mock import patch
        with ACPSession([sys.executable, str(Path(__file__).with_name('fake_acp.py'))]) as session:
            with patch.object(session, 'request', return_value={'stopReason':'end_turn'}) as wire:
                image = {'type':'image_url','image_url':{'url':'data:image/png;base64,YQ=='}}
                for content in ('/help', '  \n/clear', '$review now', '\t$_skill',
                                [{'type':'text','text':'  $deploy'}, image]):
                    with self.subTest(content=content), self.assertRaisesRegex(ACPError, 'command|skill'):
                        session.prompt('sid', content)
                wire.assert_not_called()
                for text in ('  Explain /help and $review ', '$12.50'):
                    session.prompt('sid', text)
                    self.assertEqual(wire.call_args.args[1]['prompt'], [{'type':'text','text':text}])

    def test_denial_followed_by_metadata_only_failure(self):
        import json
        for name in ('read_file', 'file', 'edit'):
            start = dict(sessionUpdate='tool_call', toolCallId='a', status='in_progress',
                         _meta={'tool_name': name})
            failed = dict(sessionUpdate='tool_call_update', toolCallId='a', status='failed')
            denied = dict(failed, rawOutput={'code':'tool_denied'})
            bridged = dict(start, toolCallId='b', _meta={'tool_name':'mcp_hermes.clock'})
            for extra in ([], [failed]):
                events = [start, denied, *extra, bridged]
                with self.subTest(name=name, extra=bool(extra)), ACPSession(
                        [sys.executable, '-u', '-c', EVENT_PEER, json.dumps(events)]) as session:
                    if not extra:
                        self.assertEqual(session.prompt('s', 'hi', timeout=3), ('', 'end_turn'))
                        continue
                    with self.assertLogs('vibe_bridge.acp_session', level='DEBUG') as logs:
                        self.assertEqual(session.prompt('s', 'hi', timeout=3), ('', 'end_turn'))
                    trace = ' '.join(logs.output)
                    self.assertIn('tool=' + name, trace)
                    self.assertIn('reason=denial_then_failed_without_output', trace)
                    self.assertIn('denied=True', trace)

    def test_unsafe_tool_diagnostics(self):
        import json
        call = dict(sessionUpdate='tool_call', toolCallId='PRIVATE_ID', status='in_progress',
                    _meta={'tool_name': 'read_file'}, rawInput={'text': 'PRIVATE_INPUT'})
        done = dict(sessionUpdate='tool_call_update', toolCallId='PRIVATE_ID', status='completed',
                    rawOutput={'text': 'PRIVATE_OUTPUT'})
        cases = [([call, done], 'executed', 'read_file'),
                 ([call], 'unfinished', 'read_file'),
                 ([done], 'orphan_update', 'missing'),
                 ([call, call], 'duplicate_start', 'read_file'),
                 ([dict(call, toolCallId=None)], 'missing_id', 'read_file'),
                 ([dict(call, _meta={'tool_name':'PRIVATE_NAME'}), dict(done, status='failed',
                   rawOutput={'error':{'code':'PRIVATE_CODE'}})], 'unconfirmed_failure', 'other'),
                 ([dict(call, _meta={'tool_name':'mcp_hermes.clock'}),
                   dict(done, _meta={'tool_name':'PRIVATE_NAME'})], 'identity_conflict', 'bridge')]
        for events, reason, tool in cases:
            with self.subTest(reason=reason), ACPSession([sys.executable, '-u', '-c', EVENT_PEER, json.dumps(events)]) as session:
                with self.assertLogs('vibe_bridge.acp_session', level='DEBUG') as logs:
                    with self.assertRaisesRegex(ACPError, 'native tool'):
                        session.prompt('s', 'PRIVATE_TEXT', timeout=3)
                self.assertGreater(len(logs.output), 1)
                self.assertNotIn('PRIVATE', '\n'.join(logs.output))
                line = logs.output[0]
                self.assertIn('reason=' + reason, line)
                self.assertIn('tool=' + tool, line)
                self.assertNotIn('PRIVATE', line)
                self.assertLess(len(line), 600)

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