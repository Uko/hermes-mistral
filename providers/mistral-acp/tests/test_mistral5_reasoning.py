import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
from agent.transports.chat_completions import ChatCompletionsTransport
from vibe_bridge.provider_profile import VibeBridgeProfile
from vibe_bridge.acp_session import ACPSession, ACPError
from vibe_bridge.broker import Bridge
from vibe_bridge.context_handoff import BoundContext, prepare_context

MODELS = ('mistral-5-flash', 'mistral-5-0-flash', 'mistral-5-nano', 'mistral-5-0-nano')

class ReasoningTests(unittest.TestCase):
    def setUp(self):
        self.profile = VibeBridgeProfile(name='mistral-vibe-bridge', base_url='https://vibe-bridge.invalid/v1', strict_client=True)

    def request(self, model, config):
        return ChatCompletionsTransport().build_kwargs(model,
            [{'role':'system','content':'identity'}, {'role':'user','content':'question'}],
            provider_profile=self.profile, provider_name=self.profile.name,
            base_url=self.profile.base_url, reasoning_config=config)

    def test_efforts(self):
        for model in MODELS:
            for effort, expected in [('minimal','low'),('low','low'),('medium','low'),('high','high'),('max','max'),('xhigh','max'),('ultra','max'),('none',None)]:
                with self.subTest(model=model, effort=effort):
                    request=self.request(model, {'enabled':True,'effort':effort})
                    self.assertEqual(request.get('reasoning_effort'),expected)

    def test_unset_disabled_and_other_models(self):
        for model, config in [(MODELS[0],None),(MODELS[1],{'enabled':False,'effort':'high'}),('mistral-large-4',{'enabled':True,'effort':'high'})]:
            self.assertNotIn('reasoning_effort', self.request(model,config))

    def test_selected_before_prompt_and_confirmed(self):
        events=[]
        session=object.__new__(ACPSession)
        def request(method,params):
            events.append((method,params))
            return {'configOptions':[{'id':'thinking','currentValue':confirmed}]}
        session.request=request
        session.prompt=lambda *a,**kw: (events.append('prompt') or ('ok','end_turn'))
        @contextmanager
        def launch(rows,model):
            yield SimpleNamespace(session=session,sid='abc',guard=BoundContext(prepare_context(rows),session,'abc'))
        @contextmanager
        def services(*args,**kwargs):
            broker=Bridge([])
            try: yield SimpleNamespace(broker=broker,session_factory=launch)
            finally: broker.close()
        with patch.object(VibeBridgeProfile,'resolve_api_key_secret',return_value=('synthetic','test')), patch('vibe_bridge.provider_profile.load_settings',return_value={}), patch('vibe_bridge.clean_no_tool.CleanNoToolClient._services',side_effect=services):
            client=self.profile.create_client()
            self.addCleanup(client.cancel)
            confirmed='high'
            req=self.request(MODELS[1],{'enabled':True,'effort':'high'})
            client.create(**req)
            self.assertEqual(events,[('session/set_config_option',{'configId':'thinking','sessionId':'abc','value':'high'}),'prompt'])
            events.clear()
            confirmed='low'
            with self.assertRaises(ACPError): client.create(**req)
            self.assertNotIn('prompt',events)
