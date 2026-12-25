"""Registered connector against an isolated Hermes runtime; no network/inference."""
import importlib.util
import json
import os
from pathlib import Path
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
from vibe_bridge.context_handoff import BoundContext, prepare_context

@unittest.skipUnless(os.environ.get('VIBE_PATCHED_RUNTIME')=='1','requires agent-bound provider seam')
class ProviderRegistrationTests(unittest.TestCase):
    def test_discovered_provider_owns_two_real_hermes_turns(self):
        import providers
        from run_agent import AIAgent
        from tools.registry import registry
        from vibe_bridge.broker import Bridge
        from vibe_bridge import provider_profile
        expected_root=os.environ.get('VIBE_EXPECT_WHEEL_ROOT')
        if expected_root:
            self.assertTrue(Path(provider_profile.__file__).resolve().is_relative_to(Path(expected_root).resolve()))
        events=[]; closed=[]
        schema={'name':'clock','description':'Synthetic clock','parameters':{'type':'object','properties':{},'additionalProperties':False}}
        registry.register(name='clock',toolset='vibe_scratch',schema=schema,handler=lambda args,**kw:events.append('clock') or json.dumps({'value':'MIDDAY'}))
        self.addCleanup(lambda:registry.deregister('clock'))
        @contextmanager
        def fake_services(tools,**kwargs):
            broker=Bridge([d['name'] for d in tools])
            @contextmanager
            def session_factory(messages,model):
                class Session:
                    def prompt(self,sid,text,*,timeout):
                        value=broker.call('clock',{},timeout=15)
                        return 'Received '+str(value),'end_turn'
                session=Session()
                yield SimpleNamespace(session=session,sid='fake',guard=BoundContext(prepare_context(messages),session,'fake'))
            try: yield SimpleNamespace(broker=broker,session_factory=session_factory)
            finally: broker.close(); closed.append(True)
        plugin=Path(__file__).resolve().parent.parent/'plugin/mistral-vibe-bridge/__init__.py'
        spec=importlib.util.spec_from_file_location('vibe_bridge_test_plugin',plugin)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        self.assertIs(providers.get_provider_profile('mistral-vibe-bridge'),module.profile)
        with patch.object(provider_profile,'load_settings',return_value={'vibe':'/synthetic/vibe','python':'/synthetic/python'}),patch.object(provider_profile,'turn_services',side_effect=fake_services),patch('tools.schemas.get_tool_definitions',return_value=[{'type':'function','function':schema}]),patch('tools.schemas.check_toolset_requirements',return_value={}),patch('hermes_cli.plugins.discover_plugins',return_value=None):
            agent=AIAgent(provider='mistral-vibe-bridge',api_key='synthetic',base_url='https://vibe-bridge.invalid/v1',model='synthetic',quiet_mode=True,skip_context_files=True,skip_memory=True,enabled_toolsets=['vibe_scratch'],max_iterations=3)
            one=agent.run_conversation('Use clock.')
            two=agent.run_conversation('Use clock again.',conversation_history=one['messages'][1:])
        self.assertIn('MIDDAY',one['final_response'])
        self.assertIn('MIDDAY',two['final_response'])
        self.assertEqual(events,['clock','clock'])
        self.assertEqual(closed,[True,True])
