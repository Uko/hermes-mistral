import contextlib
from types import SimpleNamespace
import unittest
from vibe_bridge.context_handoff import BoundContext, prepare_context
from vibe_bridge.lazy_driver import LazyContextDriver
from vibe_bridge.broker import Bridge

class LazyDriverTests(unittest.TestCase):
    def test_overlapping_initialization_cannot_create_two_sessions(self):
        import threading
        started=threading.Event(); release=threading.Event(); launches=[]
        @contextlib.contextmanager
        def launch(messages,model):
            launches.append(1); started.set(); release.wait(3)
            session=SimpleNamespace(prompt=lambda sid,text,timeout:('ok','end_turn'))
            yield SimpleNamespace(session=session,sid='s',guard=BoundContext(prepare_context(messages),session,'s'))
        broker=Bridge([]); self.addCleanup(broker.close)
        driver=LazyContextDriver(broker,launch,interrupt_owner=lambda:None); self.addCleanup(driver.shutdown)
        rows=[{'role':'system','content':'identity'},{'role':'user','content':'x'}]
        thread=threading.Thread(target=lambda:driver.create(model='m',messages=rows))
        thread.start(); self.assertTrue(started.wait(1))
        try:
            from vibe_bridge.completion_driver import DriverError
            with self.assertRaises(DriverError): driver.create(model='m',messages=rows)
        finally:
            release.set(); thread.join(3)
        self.assertEqual(launches,[1])

    def test_rejects_model_switch_mid_turn(self):
        from vibe_bridge.lazy_driver import LazyContextDriver
        from vibe_bridge.completion_driver import DriverError
        broker=Bridge(['clock']); self.addCleanup(broker.close)
        @contextlib.contextmanager
        def launch(messages,model):
            session=SimpleNamespace(prompt=lambda sid,text,timeout:(broker.call('clock',{},timeout=2),'end_turn'))
            yield SimpleNamespace(session=session,sid='s',guard=BoundContext(prepare_context(messages),session,'s'))
        driver=LazyContextDriver(broker,launch,interrupt_owner=lambda:None); self.addCleanup(driver.shutdown)
        rows=[{'role':'system','content':'identity'},{'role':'user','content':'x'}]
        first=driver.create(model='model-a',messages=rows)
        wire=first.choices[0].message.tool_calls[0].id
        result=[*rows,{'role':'tool','tool_call_id':wire,'content':'result'}]
        with self.assertRaisesRegex(DriverError,'model'): driver.create(model='model-b',messages=result)

    def test_bootstraps_exact_messages_only_at_first_completion(self):
        seen=[]; closed=[]
        class Session:
            def prompt(self,sid,text,*,timeout): return 'synthetic reply','end_turn'
        @contextlib.contextmanager
        def launch(messages,model):
            seen.append((messages,model))
            session=Session(); sid='session'
            try: yield SimpleNamespace(session=session,sid=sid,guard=BoundContext(prepare_context(messages),session,sid))
            finally: closed.append(True)
        broker=Bridge([]); self.addCleanup(broker.close)
        driver=LazyContextDriver(broker,launch,interrupt_owner=lambda:None)
        self.addCleanup(driver.shutdown)
        rows=[{'role':'system','content':'exact system'},{'role':'user','content':'current'}]
        self.assertEqual(seen,[])
        answer=driver.create(model='synthetic',messages=rows)
        self.assertEqual(answer.choices[0].message.content,'synthetic reply')
        self.assertEqual(seen,[(rows,'synthetic')])
        driver.shutdown(); self.assertEqual(closed,[True])
