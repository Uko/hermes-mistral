import unittest
from unittest.mock import patch
import httpx
import vibe_provider as v

class ContextCatalogTests(unittest.TestCase):
    def setUp(self): v._catalog_cache.clear()
    def test_shared_catalog_and_aliases(self):
        def row(model, size, aliases, chat=True):
            return dict(id=model, aliases=aliases, max_context_length=size,
                        capabilities={'completion_chat': chat})
        rows = [row('a', 100, ['latest', 'b', 'shared']), row('b', 200, ['shared']),
                row('embed', 300, ['other'], False), row('bad', True, [])]
        requests = []
        def reply(req):
            requests.append(req)
            return httpx.Response(200, json={'data': rows})
        with patch.object(v, 'dedicated_key', return_value='shared-test'), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(reply)):
            self.assertEqual(v.profile.fetch_models(), ['a', 'b', 'bad'])
            self.assertEqual(v.profile.live_context_length('latest', base_url=v.BASE), 100)
            self.assertEqual(v.profile.get_model_context_length('b'), 200)
            self.assertIsNone(v.profile.live_context_length('b', base_url='https://invalid.test'))
            for model in ('shared', 'embed', 'other', 'bad'):
                self.assertIsNone(v.profile.live_context_length(model))
            self.assertEqual(len(requests), 1)

    def test_shared_reasoning_metadata(self):
        self.assertIn('api.mistral.ai', v.profile.metadata_hostnames)
        for model in ('mistral-5-0-flash', 'mistral-5-nano', 'zai-glm-5-3', 'mistral-large-4'):
            self.assertTrue(v.profile.model_capabilities[model]['supports_reasoning'])
            self.assertEqual(v.profile.setup_reasoning_efforts(model), v._relay_effort_set(model))
        self.assertIsNone(v.profile.setup_reasoning_efforts('unknown'))

    def test_context_known_unknown_and_cache(self):
        requests=[]
        def reply(req):
            requests.append(req)
            return httpx.Response(200,json={'data':[{'id':'mistral-5-flash','max_context_length':1048576}]})
        with patch.object(v,'dedicated_key',return_value='key-a'), patch('httpx.HTTPTransport',return_value=httpx.MockTransport(reply)):
            self.assertEqual(v.profile.get_model_context_length('mistral-5-flash'),1048576)
            self.assertIsNone(v.profile.get_model_context_length('other'))
            self.assertEqual(len(requests),1)
    def test_bad_and_unavailable_catalogue(self):
        for payload in ({'data':[{'id':'mistral-5-flash','max_context_length':True}]}, {'data':None}):
            v._catalog_cache.clear()
            with patch.object(v,'dedicated_key',return_value='key-a'), patch('httpx.HTTPTransport',return_value=httpx.MockTransport(lambda req: httpx.Response(200,json=payload))):
                self.assertIsNone(v.profile.get_model_context_length('mistral-5-flash'))
        with patch.object(v,'dedicated_key',return_value='key-a'), patch('httpx.HTTPTransport',return_value=httpx.MockTransport(lambda req: httpx.Response(503))):
            self.assertIsNone(v.profile.get_model_context_length('mistral-5-flash'))
    def test_distinct_credentials_do_not_share_cache(self):
        def reply(req):
            window=100 if req.headers['authorization']=='Bearer key-a' else 200
            return httpx.Response(200,json={'data':[{'id':'x','max_context_length':window}]})
        with patch.object(v,'dedicated_key',side_effect=['key-a','key-b']), patch('httpx.HTTPTransport',return_value=httpx.MockTransport(reply)):
            self.assertEqual(v.profile.get_model_context_length('x'),100)
            self.assertEqual(v.profile.get_model_context_length('x'),200)
