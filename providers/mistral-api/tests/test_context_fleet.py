import unittest
from unittest.mock import patch
import httpx
import vibe_provider as v

class ContextCatalogTests(unittest.TestCase):
    def setUp(self): v._context_catalog_cache.clear()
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
            v._context_catalog_cache.clear()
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
