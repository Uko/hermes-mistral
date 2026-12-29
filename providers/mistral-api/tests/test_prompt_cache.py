"""Exercise native cache routing through Hermes and the SDK, not just the profile flag."""
import asyncio
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx
from agent.transports.chat_completions import ChatCompletionsTransport
from providers import register_provider
import vibe_provider as v


class PromptCacheTests(unittest.TestCase):
    def test_scoped_wire_keys(self):
        register_provider(v.profile)
        seen = []

        def reply(req):
            self.assertNotIn('x-affinity', req.headers)
            seen.append(json.loads(req.content).get('prompt_cache_key'))
            return httpx.Response(200, json={'choices': []})

        def build(session='session-a', scope=None, user='hello', system='stable'):
            messages = [{'role': 'user', 'content': user}]
            if system:
                messages.insert(0, {'role': 'system', 'content': system})
            return ChatCompletionsTransport().build_kwargs(model=v.MODEL, messages=messages,
                tools=None, provider_profile=v.profile, provider_name=v.SLUG, base_url=v.BASE,
                session_id=session, cache_scope_id=scope)

        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, patch.dict(
                os.environ, {'HERMES_HOME': a, 'MISTRAL_VIBE_API_KEY': 'synthetic'}), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(reply)):
            client = v.profile.create_client()
            self.addCleanup(client.close)
            first = build()
            client.create(**first)
            self.assertTrue(seen[0])
            self.assertNotEqual(seen[0], first['prompt_cache_key'])
            self.assertNotIn(a, seen[0])
            self.assertNotIn('session-a', seen[0])
            client.create(**build(user='later'))
            self.assertEqual(seen[-1], seen[0])
            for request in (build(session='session-b'), build(system='changed')):
                client.create(**request)
                self.assertNotEqual(seen[-1], seen[0])
            client.create(**build(scope='logical'))
            client.create(**build(session='rotated', scope='logical'))
            self.assertEqual(seen[-1], seen[-2])
            with patch.dict(os.environ, {'HERMES_HOME': b}):
                client.create(**first)
                self.assertNotEqual(seen[-1], seen[0])
            async def call():
                await client.create(**first)
            asyncio.run(call())
            self.assertEqual(seen[-1], seen[0])
            client.create(**build(session=None, system=None))
            self.assertIsNone(seen[-1])
            with self.assertRaises(RuntimeError):
                client.create(**first, extra_headers={'x-affinity': 'untrusted'})
