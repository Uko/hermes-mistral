import threading
import unittest
from types import SimpleNamespace
from vibe_bridge.broker import Bridge
from vibe_bridge.completion_driver import CompletionDriver, DriverError

class FakeVibe:
    def __init__(self, broker):
        self.broker = broker
        self.received = None
    def prompt(self, sid, text, *, timeout):
        self.prompt_text = text
        self.received = self.broker.call('clock', {'zone':'UTC'}, timeout=3)
        return '<tool_call>quoted text</tool_call> result=' + str(self.received), 'end_turn'

class CompletionDriverTests(unittest.TestCase):
    def test_structured_call_then_result_then_literal_text(self):
        broker = Bridge(['clock'])
        session = FakeVibe(broker)
        driver = CompletionDriver(broker, session, 'sid', timeout=3, interrupt_owner=lambda:None, context_guard=lambda *args:True)
        first = driver.create(model='test-model', messages=[{'role':'user','content':'use clock'}])
        msg = first.choices[0].message
        self.assertEqual(first.choices[0].finish_reason, 'tool_calls')
        self.assertEqual(msg.tool_calls[0].function.name, 'clock')
        cid = msg.tool_calls[0].id
        self.assertRegex(cid, r'^[A-Za-z0-9]{9}$')
        second = driver.create(model='test-model', messages=[{'role':'tool','tool_call_id':cid,'content':'safe result'}])
        self.assertEqual(second.choices[0].finish_reason, 'stop')
        self.assertIn('<tool_call>quoted text</tool_call>', second.choices[0].message.content)
        self.assertEqual(second.choices[0].message.tool_calls, None)
        self.assertEqual(session.received, 'safe result')
        broker.close()

    @unittest.expectedFailure
    def test_system_and_history_reach_vibe(self):
        broker=Bridge(['clock']); self.addCleanup(broker.close)
        session=FakeVibe(broker); driver=CompletionDriver(broker,session,'sid',timeout=3,interrupt_owner=lambda:None,context_guard=lambda *args:True)
        driver.create(model='test',messages=[{'role':'system','content':'SYSTEM-MARKER'},
            {'role':'user','content':'HISTORY-MARKER'},{'role':'assistant','content':'ACK'},
            {'role':'user','content':'latest'}])
        self.assertIn('SYSTEM-MARKER',session.prompt_text)
        self.assertIn('HISTORY-MARKER',session.prompt_text)

    def test_missing_context_handoff_fails_before_prompt(self):
        broker=Bridge(['clock']); self.addCleanup(broker.close)
        session=FakeVibe(broker)
        driver=CompletionDriver(broker,session,'sid',timeout=3,interrupt_owner=lambda:None)
        with self.assertRaisesRegex(DriverError,'context handoff'):
            driver.create(model='test',messages=[{'role':'system','content':'identity'},{'role':'user','content':'go'}])
        self.assertIsNone(getattr(session,'prompt_text',None))

    def test_tool_call_without_interrupt_owner_fails_closed(self):
        broker=Bridge(['clock']); self.addCleanup(broker.close)
        driver=CompletionDriver(broker,FakeVibe(broker),'sid',timeout=3,context_guard=lambda *args:True)
        with self.assertRaisesRegex(DriverError,'interrupt owner'):
            driver.create(model='test',messages=[{'role':'user','content':'use clock'}])
        self.assertEqual(broker._pending,{})

    def test_cancellation_interrupts_the_bound_hermes_owner(self):
        broker=Bridge(['clock']); self.addCleanup(broker.close)
        class Session:
            def prompt(self,sid,text,*,timeout):
                return broker.call('clock',{},timeout=3,session='mcp',request_id=7),'end_turn'
        seen=[]
        driver=CompletionDriver(broker,Session(),'sid',timeout=3,interrupt_owner=lambda:seen.append('interrupted'),context_guard=lambda *args:True)
        first=driver.create(model='test',messages=[{'role':'user','content':'go'}])
        self.assertEqual(first.choices[0].finish_reason,'tool_calls')
        self.assertTrue(broker.cancel('mcp',7))
        self.assertEqual(seen,['interrupted'])

    def test_wrong_result_id_fails_closed(self):
        broker=Bridge(['clock']); session=FakeVibe(broker); driver=CompletionDriver(broker,session,'sid',timeout=3,interrupt_owner=lambda:None,context_guard=lambda *args:True)
        driver.create(model='test',messages=[{'role':'user','content':'call clock'}])
        with self.assertRaises(DriverError):
            driver.create(model='test',messages=[{'role':'tool','tool_call_id':'wrong','content':'x'}])
        broker.close()
