"""Proactive direct-Mistral temperature settings verified against all 40 chat IDs."""
import asyncio
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import BadRequestError

from vibe_provider import BASE, MODEL, profile

REJECTION = {
    'object': 'error',
    'message': 'temperature is controlled by reasoning_effort for this model; omit it or use 1.0.',
    'type': 'invalid_request_invalid_args',
    'param': None,
    'code': '3051',
}


def completion(model):
    return httpx.Response(200, json={
        'id': 'fake', 'object': 'chat.completion', 'created': 0, 'model': model,
        'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'ok'},
                     'finish_reason': 'stop'}],
    })


class ProactiveTemperatureTests(unittest.TestCase):
    def request(self, model, temperature, async_mode=False):
        requests = []

        def fake(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'data': [
                    {'id': 'mistral-5-flash', 'capabilities': {'completion_chat': True}},
                    {'id': 'mistral-5-0-flash', 'capabilities': {'completion_chat': True}},
                    {'id': 'mistral-5-nano', 'capabilities': {'completion_chat': True}},
                    {'id': 'mistral-5-0-nano', 'capabilities': {'completion_chat': True}},
                    {'id': 'mistral-large-4', 'capabilities': {'completion_chat': True}},
                ]})
            body = json.loads(request.content)
            requests.append(body)
            return completion(body['model'])

        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {
                'HERMES_HOME': home, 'MISTRAL_VIBE_API_KEY': 'fake'}), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(fake)):
            client = profile.create_client(base_url=BASE)
            kwargs = {'model': model, 'messages': []}
            if temperature is not None:
                kwargs['temperature'] = temperature
            if async_mode:
                async def call():
                    return await client.chat.completions.create(**kwargs)
                asyncio.run(call())
            else:
                client.chat.completions.create(**kwargs)
            client.close()
        self.assertEqual(len(requests), 1, 'known restrictions must not cause a rejected first request')
        return requests[0]

    def test_mistral_5_flash_aliases_omit_nondefault_temperature(self):
        for model in ('mistral-5-flash', 'mistral-5-0-flash'):
            with self.subTest(model=model):
                self.assertNotIn('temperature', self.request(model, 0.1))

    def test_mistral_5_nano_aliases_omit_nondefault_temperature(self):
        for model in ('mistral-5-nano', 'mistral-5-0-nano'):
            with self.subTest(model=model):
                self.assertNotIn('temperature', self.request(model, 0.1))

    def test_server_permitted_explicit_default_is_preserved(self):
        body = self.request('mistral-5-flash', 1.0)
        self.assertEqual(body['temperature'], 1.0)

    def test_other_verified_models_keep_auxiliary_temperature(self):
        body = self.request('mistral-large-4', 0.1)
        self.assertEqual(body['temperature'], 0.1)

    def test_unverified_model_keeps_caller_temperature(self):
        body = self.request('mistral-large-4', 0.7)
        self.assertEqual(body['temperature'], 0.7)

    def test_async_mistral_5_aliases_omit_on_first_request(self):
        for model in ('mistral-5-flash', 'mistral-5-0-flash', 'mistral-5-nano', 'mistral-5-0-nano'):
            with self.subTest(model=model):
                self.assertNotIn('temperature', self.request(model, 0.1, async_mode=True))

    def test_exact_rejection_recovers_once_and_is_remembered_per_model(self):
        requests = []

        def fake(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'data': [
                    {'id': 'other-model', 'capabilities': {'completion_chat': True}},
                ]})
            body = json.loads(request.content)
            requests.append(body)
            if len(requests) == 1:
                return httpx.Response(400, json=REJECTION)
            return completion(body['model'])

        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {
                'HERMES_HOME': home, 'MISTRAL_VIBE_API_KEY': 'fake'}), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(fake)):
            client = profile.create_client(base_url=BASE)
            client.chat.completions.create(model=MODEL, messages=[], temperature=0.1)
            client.chat.completions.create(model=MODEL, messages=[], temperature=0.7)
            client.chat.completions.create(model='other-model', messages=[], temperature=0.7)
            client.close()

        self.assertEqual(len(requests), 4)
        self.assertEqual(requests[0]['temperature'], 0.1)
        self.assertNotIn('temperature', requests[1])
        self.assertNotIn('temperature', requests[2])
        self.assertEqual(requests[3]['temperature'], 0.7)

    def test_async_exact_rejection_recovers_without_temperature(self):
        requests = []

        def fake(request):
            body = json.loads(request.content)
            requests.append(body)
            return httpx.Response(400, json=REJECTION) if len(requests) == 1 else completion(body['model'])

        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {
                'HERMES_HOME': home, 'MISTRAL_VIBE_API_KEY': 'fake'}), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(fake)):
            client = profile.create_client(base_url=BASE)
            async def call():
                return await client.chat.completions.create(
                    model=MODEL, messages=[], temperature=0.1)
            result = asyncio.run(call())
            client.close()

        self.assertEqual(result.choices[0].message.content, 'ok')
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0]['temperature'], 0.1)
        self.assertNotIn('temperature', requests[1])

    def test_unrelated_bad_request_is_not_retried(self):
        requests = []
        error = {'message': 'temperature must be between 0 and 1',
                 'type': 'invalid_request_invalid_args', 'code': '3051'}

        def fake(request):
            requests.append(json.loads(request.content))
            return httpx.Response(400, json=error)

        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {
                'HERMES_HOME': home, 'MISTRAL_VIBE_API_KEY': 'fake'}), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(fake)):
            client = profile.create_client(base_url=BASE)
            with self.assertRaises(BadRequestError):
                client.chat.completions.create(model=MODEL, messages=[], temperature=0.1)
            client.close()
        self.assertEqual(len(requests), 1)

    def test_second_rejection_is_not_retried_in_a_loop(self):
        requests = []

        def fake(request):
            requests.append(json.loads(request.content))
            return httpx.Response(400, json=REJECTION)

        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {
                'HERMES_HOME': home, 'MISTRAL_VIBE_API_KEY': 'fake'}), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(fake)):
            client = profile.create_client(base_url=BASE)
            with self.assertRaises(BadRequestError):
                client.chat.completions.create(model=MODEL, messages=[], temperature=0.1)
            client.close()
        self.assertEqual(len(requests), 2)
        self.assertNotIn('temperature', requests[1])


if __name__ == '__main__':
    unittest.main()
