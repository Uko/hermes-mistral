"""Connector turn lifecycle and real Hermes executor, without network/inference."""
import json
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

class ProviderTurnTests(unittest.TestCase):
    def test_real_hermes_tool_roundtrip_preserves_session_until_turn_shutdown(self):
        from run_agent import AIAgent
        from tools.registry import registry
        from vibe_bridge.provider_turn import ProviderTurn
        from vibe_bridge.context_handoff import BoundContext, prepare_context
        events=[]
        schema={'name':'clock','description':'Synthetic clock','parameters':{'type':'object','properties':{},'additionalProperties':False}}
        registry.register(name='clock',toolset='vibe_scratch',schema=schema,handler=lambda args,**kw:events.append('clock') or json.dumps({'value':'MIDDAY'}))
        self.addCleanup(lambda:registry.deregister('clock'))
        closed=[]
        @contextmanager
        def services(tool_defs):
            from vibe_bridge.broker import Bridge
            broker=Bridge([d['name'] for d in tool_defs])
            @contextmanager
            def session_factory(messages,model):
                class FakeSession:
                    def prompt(self,sid,text,*,timeout):
                        value=broker.call('clock',{},timeout=15)
                        return 'The value is '+str(value),'end_turn'
                session=FakeSession()
                yield SimpleNamespace(session=session,sid='fake',guard=BoundContext(prepare_context(messages),session,'fake'))
            try: yield SimpleNamespace(broker=broker,session_factory=session_factory)
            finally: broker.close(); closed.append(True)
        with patch('tools.schemas.get_tool_definitions',return_value=[{'type':'function','function':schema}]),patch('tools.schemas.check_toolset_requirements',return_value={}),patch('agent.process_bootstrap.OpenAI'),patch('hermes_cli.plugins.discover_plugins',return_value=None):
            agent=AIAgent(api_key='synthetic',base_url='https://example.invalid/v1',model='synthetic',quiet_mode=True,skip_context_files=True,skip_memory=True,enabled_toolsets=['vibe_scratch'],max_iterations=3)
            provider=ProviderTurn(agent,services_factory=services)
            agent.client=provider; agent._create_request_openai_client=lambda **kwargs:provider
            try: result=agent.run_conversation('Use the synthetic clock.')
            finally: provider.shutdown()
        self.assertEqual(events,['clock'])
        self.assertIn('MIDDAY',result.get('final_response',''))
        self.assertEqual(closed,[True])

    def test_settings_come_from_the_bound_profile_home_not_install_path(self):
        import tempfile
        from pathlib import Path
        from vibe_bridge.provider_profile import load_settings
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'storage'/'hermes-vibe-bridge'/'settings.toml'
            path.parent.mkdir(parents=True)
            path.write_text('vibe = "/vibe"\npython = "/python"\n')
            self.assertEqual(load_settings(Path(root)),{'vibe':'/vibe','python':'/python'})
            path.write_text('vibe = "relative"\npython = "/python"\n')
            with self.assertRaises(ValueError): load_settings(Path(root))

    def test_default_model_is_not_an_unavailable_acp_identifier(self):
        import importlib.util
        from pathlib import Path
        plugin=Path(__file__).resolve().parent.parent/'plugin/mistral-vibe-bridge/__init__.py'
        spec=importlib.util.spec_from_file_location('vibe_profile_default_model_test',plugin)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        self.assertNotIn('mistral-5-0-flash',module.profile.fallback_models)

    def test_profile_binds_client_per_agent_without_overwriting_direct_provider(self):
        from vibe_bridge.provider_profile import VibeBridgeProfile
        from providers import get_provider_profile
        profile=VibeBridgeProfile(name='mistral-vibe-bridge',base_url='https://api.mistral.ai/v1',strict_client=True)
        a=SimpleNamespace(); b=SimpleNamespace()
        one=profile.create_agent_client(a,api_key='synthetic')
        self.assertIs(one,profile.create_agent_client(a,api_key='synthetic'))
        self.assertIsNot(one,profile.create_agent_client(b,api_key='synthetic'))
        self.assertEqual(profile.name,'mistral-vibe-bridge')
        self.assertIsNot(get_provider_profile('mistral-vibe'),profile)

    def test_agent_client_creates_a_fresh_turn_for_each_conversation(self):
        from vibe_bridge.provider_client import ProviderClient
        turns=[]
        class Turn:
            def __init__(self): self.closed=False
            def create(self,**kwargs): return kwargs['messages'][-1]['content']
            def shutdown(self): self.closed=True
        def factory(agent):
            turn=Turn(); turns.append(turn); return turn
        owner=SimpleNamespace()
        client=ProviderClient(owner,turn_factory=factory)
        self.assertEqual(client.create(model='m',messages=[{'role':'user','content':'first'}]),'first')
        client.close()
        self.assertFalse(turns[0].closed)
        client.finish_turn()
        self.assertTrue(turns[0].closed)
        self.assertEqual(client.create(model='m',messages=[{'role':'user','content':'second'}]),'second')
        self.assertEqual(len(turns),2)
        client.finish_turn(); self.assertTrue(turns[1].closed)

    def test_concurrent_start_is_rejected_without_launching_two_services(self):
        import threading
        from vibe_bridge.provider_turn import ProviderTurn
        from vibe_bridge.broker import Bridge
        from vibe_bridge.context_handoff import BoundContext, prepare_context
        entered=threading.Event(); release=threading.Event(); starts=[]
        broker=Bridge([]); self.addCleanup(broker.close)
        @contextmanager
        def services(tools):
            starts.append(1); entered.set(); release.wait(3)
            @contextmanager
            def launch(messages,model):
                session=SimpleNamespace(prompt=lambda sid,text,timeout:('ok','end_turn'))
                yield SimpleNamespace(session=session,sid='s',guard=BoundContext(prepare_context(messages),session,'s'))
            yield SimpleNamespace(broker=broker,session_factory=launch)
        agent=SimpleNamespace(interrupt=lambda **kw:None)
        provider=ProviderTurn(agent,services_factory=services); self.addCleanup(provider.shutdown)
        rows=[{'role':'system','content':'identity'},{'role':'user','content':'go'}]
        thread=threading.Thread(target=lambda:provider.create(model='m',messages=rows)); thread.start()
        self.assertTrue(entered.wait(1))
        try:
            with self.assertRaisesRegex(RuntimeError,'concurrent'): provider.create(model='m',messages=rows)
        finally: release.set(); thread.join(3)
        self.assertEqual(starts,[1])

    def test_rejects_changed_tools_during_same_turn(self):
        from vibe_bridge.provider_turn import ProviderTurn
        from vibe_bridge.broker import Bridge
        from vibe_bridge.context_handoff import BoundContext, prepare_context
        broker=Bridge(['clock']); self.addCleanup(broker.close)
        @contextmanager
        def services(tool_defs):
            @contextmanager
            def launch(messages,model):
                session=SimpleNamespace(prompt=lambda sid,text,timeout:(broker.call('clock',{},timeout=2),'end_turn'))
                yield SimpleNamespace(session=session,sid='s',guard=BoundContext(prepare_context(messages),session,'s'))
            yield SimpleNamespace(broker=broker,session_factory=launch)
        agent=SimpleNamespace(interrupt=lambda **kw:None)
        provider=ProviderTurn(agent,services_factory=services); self.addCleanup(provider.shutdown)
        rows=[{'role':'system','content':'identity'},{'role':'user','content':'go'}]
        tool={'type':'function','function':{'name':'clock','parameters':{'type':'object'}}}
        first=provider.create(model='m',messages=rows,tools=[tool])
        wire=first.choices[0].message.tool_calls[0].id
        rows.append({'role':'tool','tool_call_id':wire,'content':'ok'})
        altered={'type':'function','function':{'name':'clock','parameters':{'type':'object','properties':{'x':{'type':'integer'}}}}}
        with self.assertRaisesRegex(ValueError,'tools changed'):
            provider.create(model='m',messages=rows,tools=[altered])

    def test_openai_tool_schemas_are_validated_without_loss(self):
        from vibe_bridge.provider_turn import normalize_tools
        source=[{'type':'function','function':{'name':'clock','description':'Clock','parameters':{'type':'object','properties':{'zone':{'type':'string'}},'required':['zone']}}}]
        result=normalize_tools(source)
        self.assertEqual(result,[{'name':'clock','description':'Clock','inputSchema':source[0]['function']['parameters']}])
        source[0]['function']['parameters']['required'].append('x')
        self.assertEqual(result[0]['inputSchema']['required'],['zone'])
        with self.assertRaises(ValueError): normalize_tools([{'type':'function','function':{'name':'clock','parameters':{'type':'object'}}}, {'type':'function','function':{'name':'CLOCK','parameters':{'type':'object'}}}])
