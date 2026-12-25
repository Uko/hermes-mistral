import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from vibe_bridge.acp_session import ACPSession, ACPError

# Synthetic ACP peer: wait for an explicit release after first prompt arrives.
CHILD = r'''
import json,sys
held=None
for line in sys.stdin:
    r=json.loads(line)
    if r['method']=='session/prompt':
        held=r
        continue
    if r['method']=='release' and held:
        sid=held['params']['sessionId']
        print(json.dumps({'jsonrpc':'2.0','method':'session/update','params':{'sessionId':sid,'update':{'sessionUpdate':'agent_message_chunk','content':{'type':'text','text':'done'}}}}),flush=True)
        print(json.dumps({'jsonrpc':'2.0','id':held['id'],'result':{'stopReason':'end_turn'}}),flush=True)
        held=None
    print(json.dumps({'jsonrpc':'2.0','id':r['id'],'result':{}}),flush=True)
'''

class ACPTurnIsolation(unittest.TestCase):
    def test_same_session_overlap_is_rejected(self):
        with ACPSession([sys.executable,'-u','-c',CHILD]) as session:
            with ThreadPoolExecutor(max_workers=1) as pool:
                running=pool.submit(session.prompt,'s','first',timeout=3)
                deadline=time.monotonic()+2
                while time.monotonic()<deadline:
                    with session._lock:
                        active='s' in session._turn_text
                    if active: break
                    time.sleep(.005)
                self.assertTrue(active)
                with self.assertRaisesRegex(ACPError,'already active'):
                    session.prompt('s','second',timeout=1)
                session.request('release',{},timeout=2)
                self.assertEqual(running.result(timeout=2),('done','end_turn'))

    def test_timed_out_turn_makes_session_unusable(self):
        with ACPSession([sys.executable,'-u','-c',CHILD]) as session:
            with self.assertRaisesRegex(ACPError,'timed out'):
                session.prompt('s','first',timeout=.1)
            session.request('release',{},timeout=2)
            with self.assertRaisesRegex(ACPError,'cannot be reused'):
                session.prompt('s','second',timeout=1)
