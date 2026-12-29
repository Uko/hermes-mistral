"""Mistral multipart output through the production SDK and Hermes transport."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import vibe_provider as vp


class MultipartTests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(Path(vp.__file__).resolve(), Path(__file__).resolve().parents[1] / 'vibe_provider.py')
        self.parts = [{'type': 'thinking', 'thinking': [{'type': 'text', 'text': 'private'}]},
                      {'type': 'text', 'text': 'Record '}, {'type': 'text', 'text': '42.\nPending.'}]
        self.client = vp.profile.create_client()
        self.addCleanup(self.client.close)

    def request(self, stream=False):
        def reply(request):
            message = {'role': 'assistant', 'content': self.parts, **getattr(self, 'fields', {})}
            choice = {'index': 0, 'delta' if stream else 'message': message, 'finish_reason': 'stop'}
            data = {'id': 'fixture', 'model': vp.MODEL, 'created': 0, 'choices': [choice],
                    'object': 'chat.completion.chunk' if stream else 'chat.completion'}
            if stream:
                return httpx.Response(200, headers={'content-type': 'text/event-stream'},
                                      content='data: ' + json.dumps(data) + '\n\ndata: [DONE]\n\n')
            return httpx.Response(200, json=data)

        with patch.object(vp, 'dedicated_key', return_value='fixture'), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(reply)):
            return self.client.chat.completions.create(model=vp.MODEL, messages=[], stream=stream)

    def test_iteration_summary(self):
        from agent.chat_completion_helpers import _summary_text
        from agent.transports import get_transport
        agent = SimpleNamespace(_get_transport=lambda: get_transport('chat_completions'))
        result = self.request()
        self.assertEqual(result.choices[0].message.content, 'Record 42.\nPending.')
        self.assertEqual(_summary_text(agent, result), 'Record 42.\nPending.')
        self.assertEqual(result.choices[0].message.reasoning_content, 'private')
    def test_stream_delta_and_close(self):
        self.parts[0] = {'type': 'thinking', 'text': 'private'}
        with self.request(stream=True) as stream:
            chunk = next(stream)
            self.assertEqual(chunk.choices[0].delta.content, 'Record 42.\nPending.')
            self.assertEqual(chunk.choices[0].delta.reasoning_content, 'private')
            self.assertEqual(chunk.choices[0].finish_reason, 'stop')
        self.assertTrue(stream.response.is_closed)

    def test_non_text_payload_is_not_flattened(self):
        self.parts.append({'type': 'image_url', 'image_url': 'fixture'})
        self.assertEqual(self.request().choices[0].message.content, self.parts)

    def test_tool_calls_and_existing_reasoning_survive(self):
        call = {'id': 'abc123450', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}}
        self.fields = {'tool_calls': [call], 'reasoning_content': 'existing'}
        message = self.request().choices[0].message
        self.assertEqual(message.content, 'Record 42.\nPending.')
        self.assertEqual(message.reasoning_content, 'existing')
        self.assertEqual(message.tool_calls[0].id, call['id'])
