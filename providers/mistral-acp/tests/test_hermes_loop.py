"""Real Hermes dispatcher with a process-local, side-effect-free synthetic tool."""
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from vibe_bridge.broker import Bridge
from vibe_bridge.completion_driver import CompletionDriver

class FakeVibe:
    def __init__(self, broker): self.broker = broker
    def prompt(self, sid, text, *, timeout):
        self.received = self.broker.call('clock', {'zone':'UTC'}, timeout=10)
        return 'Received: ' + str(self.received), 'end_turn'

class HermesLoopTests(unittest.TestCase):
    def test_lazy_driver_request_cleanup_must_not_end_parked_tool(self):
        from contextlib import contextmanager
        from types import SimpleNamespace
        from run_agent import AIAgent
        from tools.registry import registry
        from vibe_bridge.lazy_driver import LazyContextDriver
        from vibe_bridge.context_handoff import BoundContext, prepare_context
        called=[]
        schema={'name':'clock','description':'Synthetic','parameters':{'type':'object','properties':{'zone':{'type':'string'}}}}
        registry.register(name='clock',toolset='vibe_scratch',schema=schema,handler=lambda args, **kw: called.append(args) or 'MIDDAY')
        self.addCleanup(lambda: registry.deregister('clock'))
        broker=Bridge(['clock']); self.addCleanup(broker.close)
        class Session:
            def prompt(self,sid,text,*,timeout):
                return str(broker.call('clock',{'zone':'UTC'},timeout=10,session='mcp',request_id=1)),'end_turn'
        @contextmanager
        def launch(messages,model):
            session=Session()
            try: yield SimpleNamespace(session=session,sid='s',guard=BoundContext(prepare_context(messages),session,'s'))
            finally: broker.cancel('mcp',1)
        with patch('tools.schemas.get_tool_definitions',return_value=[{'type':'function','function':schema}]), patch('tools.schemas.check_toolset_requirements',return_value={}), patch('agent.process_bootstrap.OpenAI'), patch('hermes_cli.plugins.discover_plugins',return_value=None):
            agent=AIAgent(api_key='synthetic',base_url='https://example.invalid/v1',model='mistral-5-0-flash',quiet_mode=True,skip_context_files=True,skip_memory=True,enabled_toolsets=['vibe_scratch'],max_iterations=3)
            driver=LazyContextDriver(broker,launch,timeout=10,interrupt_owner=lambda:agent.interrupt(hard_cancel=True))
            agent.client=driver; agent._create_request_openai_client=lambda **kwargs:driver
            result=agent.run_conversation('Call the clock')
            driver.shutdown()
        self.assertEqual(called,[{'zone':'UTC'}])
        self.assertIn('MIDDAY',result.get('final_response',''))

    def test_hermes_pre_tool_guard_can_deny_bridge_call(self):
        from run_agent import AIAgent
        from tools.registry import registry
        called=[]; guards=[]
        schema={'name':'clock','description':'Synthetic','parameters':{'type':'object','properties':{'zone':{'type':'string'}}}}
        registry.register(name='clock',toolset='vibe_scratch',schema=schema,handler=lambda args, **kw: called.append(args) or 'wrong')
        self.addCleanup(lambda: registry.deregister('clock'))
        broker=Bridge(['clock']); self.addCleanup(broker.close)
        fake=FakeVibe(broker); driver=CompletionDriver(broker,fake,'test',timeout=10)
        def deny(name, args, **kwargs):
            guards.append(name)
            return ('synthetic policy denial', None)
        with patch('tools.schemas.get_tool_definitions',return_value=[{'type':'function','function':schema}]), \
             patch('tools.schemas.check_toolset_requirements',return_value={}), \
             patch('agent.process_bootstrap.OpenAI'), \
             patch('hermes_cli.plugins.discover_plugins',return_value=None), \
             patch('hermes_cli.plugins._dispatch_pre_tool_call_hooks',side_effect=deny):
            agent=AIAgent(api_key='synthetic',base_url='https://example.invalid/v1',model='mistral-5-0-flash',quiet_mode=True,
                          skip_context_files=True,skip_memory=True,enabled_toolsets=['vibe_scratch'],max_iterations=3)
            driver._interrupt_owner=lambda:agent.interrupt(hard_cancel=True)
            driver._context_guard=lambda *args:True  # Synthetic dispatcher-only test; no inference.
            agent.client=driver; agent._create_request_openai_client=lambda **kwargs: driver
            agent.run_conversation('Use the clock tool.')
        self.assertIn('clock', guards)
        self.assertEqual(called, [])
        self.assertIn('synthetic policy denial', str(fake.received))

    def test_structured_bridge_call_reaches_real_hermes_dispatcher(self):
        from run_agent import AIAgent
        from tools.registry import registry
        called=[]
        schema={'name':'clock','description':'Return a synthetic test value','parameters':{'type':'object','properties':{'zone':{'type':'string'}},'required':['zone']}}
        def handler(args, **kwargs):
            called.append(args)
            return json.dumps({'test_value':'MIDDAY'})
        registry.register(name='clock',toolset='vibe_scratch',schema=schema,handler=handler)
        self.addCleanup(lambda: registry.deregister('clock'))
        tool_defs=[{'type':'function','function':schema}]
        broker=Bridge(['clock']); self.addCleanup(broker.close)
        driver=CompletionDriver(broker,FakeVibe(broker),'test',timeout=10)
        with patch('tools.schemas.get_tool_definitions',return_value=tool_defs), \
             patch('tools.schemas.check_toolset_requirements',return_value={}), \
             patch('agent.process_bootstrap.OpenAI'), \
             patch('hermes_cli.plugins.discover_plugins',return_value=None):
            agent=AIAgent(api_key='synthetic',base_url='https://example.invalid/v1',model='mistral-5-0-flash',
                          quiet_mode=True,skip_context_files=True,skip_memory=True,
                          enabled_toolsets=['vibe_scratch'],max_iterations=3)
            driver._interrupt_owner=lambda:agent.interrupt(hard_cancel=True)
            driver._context_guard=lambda *args:True  # Synthetic dispatcher-only test; no inference.
            agent.client=driver
            agent._create_request_openai_client=lambda **kwargs: driver
            result=agent.run_conversation('Use the clock tool and report its result.')
        if not called:
            print('scratch outcome:', {key: result.get(key) for key in ('error','final_response','api_calls','tool_calls')}, 'valid tools:', agent.valid_tool_names)
        self.assertEqual(called, [{'zone':'UTC'}])
        self.assertIn('MIDDAY', result.get('final_response',''))
