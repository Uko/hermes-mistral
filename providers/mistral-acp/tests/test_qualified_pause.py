import json
import sys
import unittest

from test_acp_session import EVENT_PEER
from vibe_bridge.acp_session import ACPSession, ACPError


def pause(seconds=0.25, name='self.sleep'):
    meta = dict(tool_name=name, effect_kind='tool')
    start = dict(sessionUpdate='tool_call', toolCallId='a', status='in_progress',
                 _meta=meta, rawInput=dict(seconds=seconds))
    done = dict(sessionUpdate='tool_call_update', toolCallId='a', status='completed',
                _meta=meta, rawOutput=dict(type='success', content=[],
                                          structured_content=dict(seconds=seconds)))
    return start, done


def peer(events, names=('self.sleep', 'sleep', 'self.wait', 'file_system.bash')):
    reply = dict(sessionUpdate='agent_message_chunk', content=dict(type='text', text='ok'))
    return ACPSession([sys.executable, '-u', '-c', EVENT_PEER, json.dumps([*events, reply])],
                      native_names=names)


class QualifiedPauseTests(unittest.TestCase):
    def test_bounded_pause(self):
        for seconds in (0.25, 30):
            with peer(pause(seconds)) as session:
                self.assertEqual(session.prompt('s', 'hi', timeout=3), ('ok', 'end_turn'))

    def test_no_general_native_permission(self):
        start, done = pause()
        other = pause(name='self.wait')[1]
        cases = [pause(x) for x in (False, True, 0, -1, 31, '1', None)]
        cases.extend(pause(name=n) for n in ('sleep', 'self.wait', 'file_system.bash'))
        cases.extend([(start,), (done,), (start, done, done), (start, start, done),
                      (start, other), (start, pause(2)[1]), (start, dict(done, rawOutput={})),
                      (start, dict(done, toolCallId='b')), (start, dict(done, status='failed')),
                      (start, dict(done, _meta={})), (start, dict(done, rawInput={})),
                      (start, done, dict(other, toolCallId='b'))])
        for events in cases:
            with self.subTest(events=events), peer(events) as session:
                with self.assertRaises(ACPError):
                    session.prompt('s', 'hi', timeout=3)
        with peer(pause(), names=('sleep',)) as session, self.assertRaises(ACPError):
            session.prompt('s', 'hi', timeout=3)

    def test_completed_name_only(self):
        for name, expected in [('future.pause', 'future.pause'), ('PRIVATE bad', '[invalid identifier]')]:
            start, done = pause(name=name)
            with peer([dict(start, rawInput={'PRIVATE': 1}),
                       dict(done, _meta={}, rawOutput={'secret': 'PRIVATE'})]) as session:
                with self.assertLogs('vibe_bridge.acp_session', level='WARNING') as logs:
                    with self.assertRaises(ACPError):
                        session.prompt('s', 'hi', timeout=3)
                self.assertIn('tool=' + expected, ' '.join(logs.output))
                self.assertNotIn('PRIVATE', ' '.join(logs.output))
