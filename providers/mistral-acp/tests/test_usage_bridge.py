import sys
import unittest
from vibe_bridge.acp_session import ACPSession
from vibe_bridge.broker import Bridge
from vibe_bridge.completion_driver import CompletionDriver

PEER = r'''
import json,sys
for line in sys.stdin:
    req=json.loads(line)
    sid=req['params']['sessionId']
    print(json.dumps({'jsonrpc':'2.0','method':'session/update','params':{'sessionId':sid,'update':{'sessionUpdate':'agent_message_chunk','content':{'type':'text','text':'done'}}}}),flush=True)
    print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':{'stopReason':'end_turn','usage':{'inputTokens':123,'outputTokens':17,'totalTokens':140,'cachedReadTokens':45}}}),flush=True)
'''

class UsageTests(unittest.TestCase):
    def test_final_acp_usage_reaches_streamed_hermes_completion(self):
        broker=Bridge([]); self.addCleanup(broker.close)
        with ACPSession([sys.executable,'-u','-c',PEER]) as session:
            driver=CompletionDriver(broker,session,'sid',timeout=3,interrupt_owner=lambda:None,context_guard=lambda *a:True)
            chunks=driver.create(model='mistral-5-0-flash',messages=[{'role':'user','content':'hi'}],stream=True)
            usage=chunks[-1].usage
            self.assertIsNotNone(usage)
            self.assertEqual((usage.prompt_tokens,usage.completion_tokens,usage.total_tokens),(123,17,140))
            self.assertEqual(usage.prompt_tokens_details.cached_tokens,45)

    def test_unknown_or_inconsistent_usage_is_not_fabricated(self):
        for raw in (None, {}, {'inputTokens':0,'outputTokens':0,'totalTokens':0},
                    {'inputTokens':True,'outputTokens':2,'totalTokens':3},
                    {'inputTokens':10,'outputTokens':2,'totalTokens':13},
                    {'inputTokens':10,'outputTokens':2,'totalTokens':12,'cachedReadTokens':11}):
            with self.subTest(raw=raw):
                self.assertIsNone(CompletionDriver._usage(raw))

    def test_tool_handoff_does_not_count_turn_usage_twice(self):
        from vibe_bridge.acp_session import PromptResult
        broker=Bridge(['clock']); self.addCleanup(broker.close)
        class Session:
            def prompt(self,sid,text,*,timeout):
                broker.call('clock',{},timeout=3)
                return PromptResult('done','end_turn',{'inputTokens':123,'outputTokens':17,'totalTokens':140})
        driver=CompletionDriver(broker,Session(),'sid',timeout=3,interrupt_owner=lambda:None,context_guard=lambda *a:True)
        first=driver.create(model='test',messages=[{'role':'user','content':'go'}])
        self.assertIsNone(first.usage)
        call_id=first.choices[0].message.tool_calls[0].id
        final=driver.create(model='test',messages=[{'role':'tool','tool_call_id':call_id,'content':'ok'}])
        self.assertEqual(final.usage.total_tokens,140)
