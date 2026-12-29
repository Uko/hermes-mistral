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
        self.profile = VibeBridgeProfile(name='mistral-acp', base_url='https://vibe-bridge.invalid/v1', strict_client=True)

    def request(self, model, config):
        return ChatCompletionsTransport().build_kwargs(model,
            [{'role':'system','content':'identity'}, {'role':'user','content':'question'}],
            provider_profile=self.profile, provider_name=self.profile.name,
            base_url=self.profile.base_url, reasoning_config=config)

    def test_nano_alias_confirmation(self):
        session = object.__new__(ACPSession)
        session._thinking_levels = {}
        for requested, current, ok in [('mistral-5-nano', 'mistral-5-0-nano', True),
                                       ('mistral-5-nano', 'mistral-5-0-flash', False),
                                       ('mistral-5-nano', 'mistral-5-1-nano', False),
                                       ('mistral-5-0-nano', 'mistral-5-nano', False)]:
            result = {'configOptions':[{'id':'model', 'currentValue':current}]}
            with self.subTest(current=current), patch.object(session, 'request', return_value=result) as wire:
                if ok:
                    session.select_model('s', requested)
                else:
                    with self.assertRaises(ACPError):
                        session.select_model('s', requested)
                self.assertEqual(wire.call_args.args[1]['value'],requested)

    def test_efforts(self):
        for model in MODELS:
            for effort, expected in [('minimal','low'),('low','low'),('medium','medium'),('high','high'),('max','max'),('xhigh','max'),('ultra','max'),('none',None)]:
                with self.subTest(model=model, effort=effort):
                    request=self.request(model, {'enabled':True,'effort':effort})
                    self.assertEqual(request.get('reasoning_effort'),expected)

    def test_unset_disabled_and_other_models(self):
        for model, config in [(MODELS[0],None),(MODELS[1],{'enabled':False,'effort':'high'}),('mistral-large-4',{'enabled':False,'effort':'high'})]:
            self.assertNotIn('reasoning_effort', self.request(model,config))

    def test_selected_before_prompt_and_confirmed(self):
        events=[]
        import sys
        session=ACPSession([sys.executable, '-c', 'import sys; sys.stdin.read()'])
        self.addCleanup(session.close)
        def request(method,params):
            events.append((method,params))
            if params['configId']=='model':
                return {'configOptions':[{'id':'model','currentValue':params['value']},
                    {'id':'thinking','type':'select','options':[{'value':x} for x in levels]}]}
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
            for model, levels, requested, confirmed in [
                    ('mistral-large-4', ['high','medium','low'], 'medium', 'medium'),
                    (MODELS[1], ['low','high','max'], 'medium', 'low'),
                    ('other', ['high','low'], 'max', 'high')]:
                session.select_model('abc', model)
                events.clear()
                client.create(**self.request(model, {'enabled':True,'effort':requested}))
                self.assertEqual(events,[('session/set_config_option',{'configId':'thinking','sessionId':'abc','value':confirmed}),'prompt'])
            levels=['high','max']
            session.select_model('abc', MODELS[1])
            events.clear()
            with self.assertRaises(ACPError):
                client.create(**self.request(MODELS[1],{'enabled':True,'effort':'low'}))
            self.assertEqual(events,[])
            confirmed='high'
            req=self.request(MODELS[1],{'enabled':True,'effort':'high'})
            client.create(**req)
            self.assertEqual(events,[('session/set_config_option',{'configId':'thinking','sessionId':'abc','value':'high'}),'prompt'])
            events.clear()
            confirmed='low'
            with self.assertRaises(ACPError): client.create(**req)
            self.assertNotIn('prompt',events)
