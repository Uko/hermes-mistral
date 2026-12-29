import sys
import unittest
from vibe_bridge.acp_session import ACPSession
from vibe_bridge.broker import Bridge
from vibe_bridge.completion_driver import CompletionDriver

PEER = r'''
import json,sys
for line in sys.stdin:
 r=json.loads(line); sid=r['params']['sessionId']
 def usage(used,prompt,completion):
  print(json.dumps({'jsonrpc':'2.0','method':'session/update','params':{'sessionId':sid,'update':{'sessionUpdate':'usage_update','used':used,'size':400000,'_meta':{'promptTokens':prompt,'completionTokens':completion}}}}),flush=True)
 if r['method']=='session/baseline':
  usage(90,100,10); result={}
 else:
  usage(200,200,30);usage(260,400,50)
  message={'sessionUpdate':'agent_message_chunk','content':{'type':'text','text':'hi'}}
  print(json.dumps({'jsonrpc':'2.0','method':'session/update','params':{'sessionId':sid,'update':message}}),flush=True)
  result={'stopReason':'end_turn','usage':{'inputTokens':300,'outputTokens':40,'totalTokens':340}}
 print(json.dumps({'jsonrpc':'2.0','id':r['id'],'result':result}),flush=True)
'''


class ContextUsageTests(unittest.TestCase):
    def exercise(self, baseline, initial_prompt_tokens=None):
        broker = Bridge([])
        self.addCleanup(broker.close)
        with ACPSession([sys.executable, '-u', '-c', PEER]) as session:
            if baseline:
                session.request('session/baseline', {'sessionId': 's'})
            driver = CompletionDriver(
                broker, session, 's', timeout=3,
                interrupt_owner=lambda: None, context_guard=lambda *a: True,
                initial_prompt_tokens=initial_prompt_tokens,
            )
            return driver.create(
                model='m', messages=[{'role': 'user', 'content': 'hi'}], stream=True,
            )[-1].usage

    def test_context_gauge_and_initial_estimate_are_separate_from_aggregate_usage(self):
        usage = self.exercise(baseline=True, initial_prompt_tokens=123)
        self.assertEqual((usage.prompt_tokens, usage.completion_tokens), (300, 40))
        self.assertEqual(usage.hermes_context_tokens, 260)
        self.assertEqual(usage.initial_prompt_tokens, 123)

    def test_missing_baseline_does_not_invent_context_gauge(self):
        usage = self.exercise(baseline=False)
        self.assertEqual((usage.prompt_tokens, usage.completion_tokens), (300, 40))
        self.assertIsNone(usage.hermes_context_tokens)


if __name__ == '__main__':
    unittest.main()
