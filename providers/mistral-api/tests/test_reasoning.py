"""Reasoning-effort contract: top-level wire field, relay-verified vocabularies.

The relay at https://api.mistral.ai/v1 validates a top-level ``reasoning_effort``
per model (HTTP 400 code 3051 lists the supported set — live-verified 2026-10-03):
zai-glm-5-3 / zai-glm-5 / zai-glm-latest accept low/high/max, zai-glm-5-2 also
accepts medium. Thinking cannot be disabled on this wire ('none' is rejected).
"""
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx

from vibe_provider import profile, MODEL, BASE, UA
from providers import register_provider


class ReasoningExtrasTests(unittest.TestCase):
    """build_api_kwargs_extras: clamp the requested effort onto the relay vocabulary."""

    def test_glm_5_3_clamps_unsupported_medium_to_low(self):
        extra_body, top_level = profile.build_api_kwargs_extras(
            reasoning_config={'enabled': True, 'effort': 'medium'}, model='zai-glm-5-3')
        self.assertEqual(extra_body, {})
        self.assertEqual(top_level, {'reasoning_effort': 'low'})

    def test_glm_5_3_supported_levels_pass_verbatim(self):
        for effort in ('low', 'high', 'max'):
            with self.subTest(effort=effort):
                _, top_level = profile.build_api_kwargs_extras(
                    reasoning_config={'enabled': True, 'effort': effort}, model='zai-glm-5-3')
                self.assertEqual(top_level, {'reasoning_effort': effort})

    def test_glm_5_2_keeps_medium_verbatim(self):
        for effort in ('low', 'medium', 'high', 'max'):
            with self.subTest(effort=effort):
                _, top_level = profile.build_api_kwargs_extras(
                    reasoning_config={'enabled': True, 'effort': effort}, model='zai-glm-5-2')
                self.assertEqual(top_level, {'reasoning_effort': effort})

    def test_clamping_never_escalates(self):
        # xhigh follows the vendor top-tier convention (mirrors GLM53_OVERRIDES in
        # agent.reasoning_effort: xhigh requests the top tier, consulted before
        # the nearest-weaker clamp); every other unsupported level weakens.
        cases = [('xhigh', 'max'), ('minimal', 'low'), ('ultra', 'max')]
        for requested, expected in cases:
            with self.subTest(requested=requested):
                _, top_level = profile.build_api_kwargs_extras(
                    reasoning_config={'enabled': True, 'effort': requested}, model='zai-glm-5-3')
                self.assertEqual(top_level, {'reasoning_effort': expected})

    def test_disabled_unset_or_none_emits_nothing(self):
        for config in ({'enabled': False, 'effort': 'high'}, None,
                       {'enabled': True, 'effort': 'none'}):
            with self.subTest(config=config):
                self.assertEqual(profile.build_api_kwargs_extras(
                    reasoning_config=config, model='zai-glm-5-3'), ({}, {}))

    def test_added_high_only_models_never_raise_lower_requests(self):
        for model in (MODEL, 'mistral-medium-3', 'mistral-medium-3-5', 'mistral-medium-latest',
                      'mistral-medium-2604', 'mistral-small-latest', 'mistral-small-2603',
                      'magistral-medium-latest', 'magistral-small-latest'):
            self.assertEqual(profile.setup_reasoning_efforts(model), ('high',))
            self.assertTrue(profile.model_capabilities[model]['supports_reasoning'])
            for effort in ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'):
                with self.subTest(model=model, effort=effort):
                    expected = {'reasoning_effort': 'high'} if effort in ('high', 'xhigh', 'max') else {}
                    self.assertEqual(profile.build_api_kwargs_extras(model=model,
                        reasoning_config={'enabled': True, 'effort': effort}), ({}, expected))
            self.assertEqual(profile.build_api_kwargs_extras(model=model,
                reasoning_config={'enabled': False, 'effort': 'high'}), ({}, {}))

    def test_added_deepseek_efforts(self):
        for model in ('deepseek-v4-1-flash-1017', 'deepseek-v4.1-flash', 'deepseek-ai/deepseek-v4'):
            self.assertEqual(profile.setup_reasoning_efforts(model), ('low', 'high', 'max'))
            for effort, wire in [('low', 'low'), ('medium', 'low'), ('high', 'high'), ('max', 'max')]:
                self.assertEqual(profile.build_api_kwargs_extras(model=model,
                    reasoning_config={'enabled': True, 'effort': effort}), ({}, {'reasoning_effort': wire}))
        for model in ('deepseek-v40', 'mistral-medium-30', 'not-mistral-medium-3'):
            self.assertIsNone(profile.setup_reasoning_efforts(model))

    def test_only_verified_glm_models_emit(self):
        """Fail-closed: non-GLM and unverified GLM versions keep the relay default."""
        for model in (MODEL, 'mistral-medium-latest', 'zai-glm-6', 'zai-glm-4-5', 'some-model'):
            with self.subTest(model=model):
                self.assertEqual(profile.build_api_kwargs_extras(
                    reasoning_config={'enabled': True, 'effort': 'medium'}, model=model), ({}, {}))

    def test_glm_5_and_latest_share_the_5_3_vocabulary(self):
        for model in ('zai-glm-5', 'zai-glm-latest', 'zai-glm-5-3-900k'):
            with self.subTest(model=model):
                _, top_level = profile.build_api_kwargs_extras(
                    reasoning_config={'enabled': True, 'effort': 'medium'}, model=model)
                self.assertEqual(top_level, {'reasoning_effort': 'low'})

    def test_large4_accepts_low_medium_high_verbatim(self):
        """Relay-verified 2026-11-10: mistral-large-4/-4-0 take low/medium/high."""
        for model in ('mistral-large-4', 'mistral-large-4-0'):
            for effort in ('low', 'medium', 'high'):
                with self.subTest(model=model, effort=effort):
                    _, top_level = profile.build_api_kwargs_extras(
                        reasoning_config={'enabled': True, 'effort': effort}, model=model)
                    self.assertEqual(top_level, {'reasoning_effort': effort})

    def test_large4_clamps_unsupported_levels_downward(self):
        # max/xhigh -> high (nearest weaker), minimal -> low, ultra -> high;
        # the clamp never escalates and 'none' emits nothing (400 on this wire).
        cases = [('max', 'high'), ('xhigh', 'high'), ('minimal', 'low'),
                 ('ultra', 'high'), ('none', None)]
        for requested, expected in cases:
            with self.subTest(requested=requested):
                _, top_level = profile.build_api_kwargs_extras(
                    reasoning_config={'enabled': True, 'effort': requested},
                    model='mistral-large-4')
                if expected is None:
                    self.assertEqual(top_level, {})
                else:
                    self.assertEqual(top_level, {'reasoning_effort': expected})

    def test_large4_disabled_or_unset_emits_nothing(self):
        for config in ({'enabled': False, 'effort': 'high'}, None,
                       {'enabled': True, 'effort': ''}):
            with self.subTest(config=config):
                self.assertEqual(profile.build_api_kwargs_extras(
                    reasoning_config=config, model='mistral-large-4'), ({}, {}))

    def test_large_latest_stays_fail_closed(self):
        # Live 2026-11-10: mistral-large-latest rejects the field entirely
        # ("reasoning_effort is not enabled"), unlike large-4.
        for model in ('mistral-large-latest', 'mistral-large-2512'):
            with self.subTest(model=model):
                self.assertEqual(profile.build_api_kwargs_extras(
                    reasoning_config={'enabled': True, 'effort': 'medium'}, model=model), ({}, {}))

    def test_mistral5_flash_nano_accept_low_high_max_verbatim(self):
        """Relay-verified 2026-12-23: mistral-5-flash/-0-flash/-nano/-0-nano take low/high/max."""
        for model in ('mistral-5-flash', 'mistral-5-0-flash',
                      'mistral-5-nano', 'mistral-5-0-nano'):
            for effort in ('low', 'high', 'max'):
                with self.subTest(model=model, effort=effort):
                    _, top_level = profile.build_api_kwargs_extras(
                        reasoning_config={'enabled': True, 'effort': effort}, model=model)
                    self.assertEqual(top_level, {'reasoning_effort': effort})

    def test_mistral5_clamps_unsupported_levels(self):
        # medium -> low (nearest weaker), xhigh -> max (top-tier mapping),
        # minimal -> low, none emits nothing (400 on this wire).
        cases = [('medium', 'low'), ('xhigh', 'max'), ('minimal', 'low'),
                 ('ultra', 'max'), ('none', None)]
        for requested, expected in cases:
            with self.subTest(requested=requested):
                _, top_level = profile.build_api_kwargs_extras(
                    reasoning_config={'enabled': True, 'effort': requested},
                    model='mistral-5-flash')
                if expected is None:
                    self.assertEqual(top_level, {})
                else:
                    self.assertEqual(top_level, {'reasoning_effort': expected})

    def test_mistral5_disabled_or_unset_emits_nothing(self):
        for config in ({'enabled': False, 'effort': 'high'}, None,
                       {'enabled': True, 'effort': ''}):
            with self.subTest(config=config):
                self.assertEqual(profile.build_api_kwargs_extras(
                    reasoning_config=config, model='mistral-5-flash'), ({}, {}))


class ReasoningWireTests(unittest.TestCase):
    """The full request path: transport kwargs and the guarded client's wire body."""

    def test_transport_puts_clamped_effort_at_top_level(self):
        from agent.transports.chat_completions import ChatCompletionsTransport
        register_provider(profile)
        kwargs = ChatCompletionsTransport().build_kwargs(
            model='zai-glm-5-3',
            messages=[{'role': 'user', 'content': 'ping'}],
            tools=None,
            provider_profile=profile,
            reasoning_config={'enabled': True, 'effort': 'medium'},
            base_url=BASE,
            provider_name='mistral-api',
        )
        self.assertEqual(kwargs.get('reasoning_effort'), 'low')
        self.assertNotIn('reasoning_effort', kwargs.get('extra_body') or {})

    def test_guarded_client_sends_top_level_effort_without_extra_body(self):
        """The guard rejects extra_body but must pass a top-level reasoning_effort."""
        bodies = []

        def fake(req):
            bodies.append(json.loads(req.content))
            self.assertEqual(str(req.url), BASE + '/chat/completions')
            return httpx.Response(200, json={'id': 'fake', 'object': 'chat.completion',
                'created': 0, 'model': 'zai-glm-5-3',
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'ok'},
                             'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}})

        catalog = {'data': [{'id': 'zai-glm-5-3', 'capabilities': {'completion_chat': True}}]}
        responses = {BASE + '/models': catalog}

        def transport(req):
            if str(req.url) == BASE + '/models':
                return httpx.Response(200, json=responses[str(req.url)])
            return fake(req)

        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {
                'HERMES_HOME': home, 'MISTRAL_VIBE_API_KEY': 'fake-key'}), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(transport)):
            client = profile.create_client(base_url=BASE)
            result = client.chat.completions.create(
                model='zai-glm-5-3', messages=[{'role': 'user', 'content': 'hi'}],
                reasoning_effort='low')
            client.close()
        self.assertEqual(result.choices[0].message.content, 'ok')
        self.assertEqual(bodies[-1]['reasoning_effort'], 'low')
        self.assertEqual(bodies[-1]['model'], 'zai-glm-5-3')
        self.assertNotIn('extra_body', bodies[-1])
        self.assertNotIn('thinking', bodies[-1])


if __name__ == '__main__':
    unittest.main()
