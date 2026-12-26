"""Interrupt the real scratch Hermes execution owner from a bridge cancellation."""
import json
import threading
import time
import unittest
from unittest.mock import patch
from vibe_bridge.broker import Bridge
from vibe_bridge.completion_driver import CompletionDriver

class HermesCancelTest(unittest.TestCase):
    def test_cancel_signals_real_hermes_tool_worker(self):
        from run_agent import AIAgent
        from tools.registry import registry
        from tools.context import is_interrupted
        started=threading.Event(); interrupted=threading.Event()
        schema={'name':'clock','description':'synthetic wait','parameters':{'type':'object','properties':{}}}
        def fake_handler(args,**kwargs):
            started.set(); deadline=time.monotonic()+8
            while time.monotonic()<deadline:
                if is_interrupted():
                    interrupted.set(); break
                time.sleep(.01)
            return json.dumps({'stopped':interrupted.is_set()})
        registry.register(name='clock',toolset='vibe_scratch',schema=schema,handler=fake_handler)
        self.addCleanup(lambda:registry.deregister('clock'))
        broker=Bridge(['clock']); self.addCleanup(broker.close)
        class Session:
            def prompt(self,sid,text,*,timeout):
                return broker.call('clock',{},timeout=10,session='mcp',request_id=8),'end_turn'
        with patch('tools.schemas.get_tool_definitions',return_value=[{'type':'function','function':schema}]), \
             patch('tools.schemas.check_toolset_requirements',return_value={}), \
             patch('agent.process_bootstrap.OpenAI'), \
             patch('hermes_cli.plugins.discover_plugins',return_value=None):
            agent=AIAgent(api_key='synthetic',base_url='https://example.invalid/v1',model='mistral-5-0-flash',quiet_mode=True,
                skip_context_files=True,skip_memory=True,enabled_toolsets=['vibe_scratch'],max_iterations=3)
            driver=CompletionDriver(broker,Session(),'sid',timeout=10,interrupt_owner=lambda:agent.interrupt(hard_cancel=True),context_guard=lambda *args:True)
            agent.client=driver; agent._create_request_openai_client=lambda **kw:driver
            thread=threading.Thread(target=lambda:agent.run_conversation('Use the synthetic clock tool.'))
            thread.start()
            try:
                self.assertTrue(started.wait(8),'tool did not start')
                self.assertTrue(broker.cancel('mcp',8))
                self.assertTrue(interrupted.wait(4),'Hermes tool worker did not see interrupt')
            finally:
                broker.close(); thread.join(12)
            self.assertFalse(thread.is_alive())
