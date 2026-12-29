import json
import os
import sys
import unittest
from unittest.mock import patch

from test_acp_session import EVENT_PEER
from vibe_bridge.acp_session import ACPSession
from vibe_bridge.broker import Bridge
from vibe_bridge.completion_driver import CompletionDriver, DriverError
from vibe_bridge.provider_profile import register
from agent.error_classifier import classify_api_error


def failed(name='skill', effect='skill', code='skill_read_failed'):
    return dict(sessionUpdate='tool_call', toolCallId='a', status='failed',
                _meta=dict(tool_name=name, effect_kind=effect),
                rawOutput={'error': {'code': code, 'message': 'PRIVATE'}})


class Modes(unittest.TestCase):
    def exercise(self, events, strict, expect, stop='end_turn'):
        peer = EVENT_PEER.replace('end_turn', stop)
        reply = dict(sessionUpdate='agent_message_chunk', content=dict(type='text', text='done'))
        broker = Bridge([])
        self.addCleanup(broker.close)
        profile = register()
        with patch.dict(os.environ, MISTRAL_ACP_STRICT=str(strict).lower()), ACPSession(
                [sys.executable, '-u', '-c', peer, json.dumps(events+[reply])],
                native_names=['skill','bash','read_file','web_search','edit','future_tool'], tools=['terminal','search']) as session:
            driver = CompletionDriver(broker, session, 's', context_guard=lambda *args: True)
            def run():
                return driver.create(model='m', messages=[{'role':'user','content':'hi'}])
            if expect == 'answer':
                self.assertEqual(run().choices[0].message.content, 'done')
            else:
                with self.assertRaises(DriverError) as caught:
                    run()
                verdict = classify_api_error(caught.exception, provider=profile.name, model='m')
                self.assertEqual(verdict.should_fallback, expect == 'switch')
                self.assertEqual(verdict.retryable, expect == 'retry')
                return verdict

    def test_unregistered_stop(self):
        from agent.turn_failure_copy import nonretryable_copy
        for strict in (True, False):
            for name in ('orbit_probe', 'mcp_hermes.no_such_tool', 'external.tool-x'):
                miss = failed(name, 'tool', 'invalid_tool_call')
                for events in ([miss], [dict(miss, status='in_progress'),
                        dict(sessionUpdate='tool_call_update', toolCallId='a', status='failed')]):
                    with self.subTest(strict=strict, name=name, steps=len(events)):
                        verdict = self.exercise(events, strict, 'block')
                        text = nonretryable_copy(verdict, provider='mistral-acp', model='m', summary='')
                        self.assertEqual(text, f'Tool `{name}` failed to run. It belongs to neither Vibe nor Hermes, so I’m stopping execution here.')
            verdict = self.exercise([failed('bad` @everyone\nPRIVATE', 'tool')], strict, 'block')
            self.assertNotIn('PRIVATE', str(verdict.error_context))
            self.assertNotIn('@everyone', str(verdict.error_context))
            self.exercise([failed('mcp_hermes.terminal','tool')], strict, 'answer')

    def test_catalogue_preflight(self):
        for strict in (True, False):
            for name, effect in [('bash','shell'), ('future_tool','tool')]:
                for code in ('invalid_tool_call', 'capability_unavailable'):
                    self.exercise([failed(name, effect, code)], strict, 'answer')
        miss = failed('future_tool', 'tool', 'invalid_tool_call')
        self.exercise([dict(miss, status='completed')], True, 'block')
        self.exercise([dict(miss, status='in_progress'),
                       dict(miss, sessionUpdate='tool_call_update')], True, 'block')
        self.exercise([dict(miss, rawOutput={'error':{'code':'invalid_tool_call'},
                                            'code':'command_failed'})], True, 'block')

    def test_coded_search_miss_and_unbound_shell(self):
        for strict in (True, False):
            self.exercise([failed('web_search', 'web_search', 'search_failed')], strict, 'answer')
            self.exercise([failed('bash', 'shell', 'capability_unavailable')], strict, 'answer')
        self.exercise([failed('web_search', 'shell', 'search_failed')], True, 'block')
        self.exercise([failed('bash', 'shell', 'command_failed')], True, 'block')
        started = dict(failed('bash', 'shell'), status='in_progress', rawOutput=None)
        self.exercise([started, dict(failed('bash', 'shell', 'capability_unavailable'),
                                    sessionUpdate='tool_call_update')], True, 'block')

    def test_expected_routing_miss(self):
        bare = failed('terminal', 'tool', 'capability_unavailable')
        starts = [dict(sessionUpdate='tool_call', toolCallId=str(i), status='in_progress',
                       _meta=dict(tool_name='bash', effect_kind='shell')) for i in range(2)]
        denials = [dict(event, sessionUpdate='tool_call_update', status='failed',
                        rawOutput={'error': {'code': 'tool_denied'}}) for event in starts]
        discovery = [dict(sessionUpdate='tool_call', toolCallId=str(i), status='completed',
                          _meta=dict(tool_name='search_tool_functions')) for i in range(2, 4)]
        events = [bare, *starts, *denials, *discovery]
        for i in range(4, 8):
            call = dict(sessionUpdate='tool_call', toolCallId=str(i), status='in_progress',
                        _meta=dict(tool_name='mcp_hermes.hermes_terminal', effect_kind='tool'))
            events.extend([call, dict(call, sessionUpdate='tool_call_update', status='completed')])
        for strict in (True, False):
            with self.subTest(strict=strict), self.assertLogs('vibe_bridge.acp_session', 'WARNING') as logs:
                self.exercise(events, strict, 'answer')
            self.assertIn('outcome=lookup_recovered', logs.output[0])
            self.assertNotIn('PRIVATE', str(logs.output))
        self.exercise(events, True, 'switch', 'max_tokens')
        self.exercise(events, True, 'block', 'cancelled')

    def test_read_miss_with_parallel_bridge_calls(self):
        events = [failed(code='unrecognised')]

        def batch(first, count):
            calls = [dict(sessionUpdate='tool_call', toolCallId=str(i), status='in_progress',
                          _meta=dict(tool_name='mcp_hermes.hermes_search', effect_kind='tool'))
                     for i in range(first, first + count)]
            events.extend(calls)
            events.extend(dict(c, sessionUpdate='tool_call_update', status='completed') for c in calls)

        batch(2, 3)
        batch(5, 4)
        events.extend(dict(failed('mcp_hermes.hermes_search', 'tool'), toolCallId=str(i)) for i in range(9, 12))
        reads = [dict(sessionUpdate='tool_call', toolCallId=str(i), status='in_progress',
                      _meta=dict(tool_name='read_file', effect_kind='file_read')) for i in (12, 13)]
        events.extend(reads)
        events.extend(dict(r, sessionUpdate='tool_call_update', status='failed',
                           rawOutput={'error': {'code': 'tool_denied'}}) for r in reads)
        events.append(dict(sessionUpdate='tool_call', toolCallId='14', status='completed',
                           _meta=dict(tool_name='search_tool_functions')))
        batch(15, 1)
        batch(16, 3)
        self.assertEqual(len(events), 31)
        with self.assertLogs('vibe_bridge.acp_session', 'WARNING') as logs:
            self.exercise(events, True, 'answer')
        self.assertIn('outcome=lookup_recovered strict=True', logs.output[0])
        self.exercise(events + [dict(failed('bash', 'shell'), toolCallId='unsafe')], True, 'block')
        self.exercise(events, True, 'block', 'cancelled')
        self.exercise(events, True, 'switch', 'max_tokens')

    def test_modes(self):
        for strict in (True, False):
            for event in [failed(), failed(code='unrecognised'), failed('read_file','file_read')]:
                with self.subTest(strict=strict, event=event):
                    self.exercise([event], strict, 'answer')
            for event in [failed('bash','shell'), dict(failed(),status='completed'),
                          dict(failed(),status='in_progress'), dict(failed(),toolCallId=None)]:
                self.exercise([event], strict, 'block' if strict else 'retry')
            self.exercise([failed(code='tool_denied')], strict, 'answer')
            self.exercise([], strict, 'switch' if strict else 'retry', 'max_tokens')
            self.exercise([], strict, 'block', 'cancelled')
            if not strict:
                self.exercise([], strict, 'retry', 'refusal')
    def test_debug_on_info_host(self):
        import subprocess
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as root:
            env = dict(os.environ, HOME=root, HERMES_HOME=root, MISTRAL_ACP_LOG_LEVEL='DEBUG')
            code = """
import hermes_logging as h
h.setup_logging(mode='gateway')
from test_provider_modes import Modes, failed
Modes().exercise([failed()], True, 'answer')
import logging
logging.getLogger('vibe_bridge.acp_session').setLevel(logging.WARNING)
Modes().exercise([failed()], False, 'answer')
Modes().exercise([failed(code='unknown_skill')], False, 'answer')
Modes().exercise([failed('bash','shell','tool_denied')], False, 'answer')
Modes().exercise([failed('bash','shell')], False, 'retry')
h.flush_log_queue()
h.drain_log_queue()
"""
            subprocess.run([sys.executable, '-B', '-c', code], env=env, check=True, timeout=45)
            logs = (Path(root)/'logs/agent.log').read_text()
            for strict in ('True', 'False'):
                self.assertEqual(logs.count('outcome=lookup_recovered strict=' + strict), 1)
            for kind in ('skill_preflight', 'denial'):
                self.assertEqual(logs.count('outcome=' + kind + '_recovered'), 1)
            self.assertEqual(logs.count('ACP recovery action=retry_allowed failure=prompt_uncertain'), 1)
            self.assertIn('duplicate_risk=true', logs)
            self.assertNotIn('error.code=skill_read_failed', logs)
            paths = list((Path(root)/'storage/hermes-vibe-bridge/diagnostics').glob('acp-*.log'))
            self.assertEqual(len(paths), 1)
            self.assertEqual(paths[0].stat().st_mode & 0o777, 0o600)
            text = paths[0].read_text()
            self.assertIn('error.code=skill_read_failed', text)
            self.assertNotIn('PRIVATE', text+logs)
    @patch.dict(os.environ, MISTRAL_ACP_STRICT='false')
    def test_host_retries_uncertain_turn_with_history(self):
        from contextlib import contextmanager
        from types import SimpleNamespace
        from run_agent import AIAgent
        from tools.registry import registry
        profile = register()
        histories, calls = [], []
        name = 'probe_retry_clock'
        schema = dict(name=name, description='Fixture clock', parameters=dict(type='object', properties={}))
        registry.register(name=name, toolset='acp_test', schema=schema,
                          handler=lambda args, **kw: calls.append(args) or 'MIDDAY')
        self.addCleanup(lambda: registry.deregister(name))

        @contextmanager
        def services(tools, **kwargs):
            broker = Bridge([name])
            class Peer(ACPSession):
                def request(self, *args, **kw):
                    if len(histories) == 1:
                        broker.call(name, {}, timeout=10)
                    return super().request(*args, **kw)
            @contextmanager
            def launch(rows, model):
                histories.append([r['content'] for r in rows if r['role'] == 'tool'])
                events = [failed('bash','shell')] if len(histories) == 1 else [
                    dict(sessionUpdate='agent_message_chunk', content=dict(type='text', text='MIDDAY'))]
                with Peer([sys.executable, '-u', '-c', EVENT_PEER, json.dumps(events)]) as session:
                    yield SimpleNamespace(session=session, sid='s', guard=lambda *a: True)
            try:
                yield SimpleNamespace(broker=broker, session_factory=launch)
            finally:
                broker.close()

        with (patch('tools.schemas.get_tool_definitions',return_value=[dict(type='function',function=schema)]),
              patch('tools.schemas.check_toolset_requirements',return_value={}),
              patch('agent.process_bootstrap.OpenAI'),
              patch('hermes_cli.plugins.discover_plugins',return_value=None),
              patch('vibe_bridge.provider_profile.load_settings',return_value=dict(vibe='test',python='test')),
              patch('vibe_bridge.provider_profile.turn_services', side_effect=services)):
            agent = AIAgent(api_key='synthetic',base_url='https://example.invalid/v1',
                            model='mistral-5-0-nano',quiet_mode=True,
                            skip_context_files=True,skip_memory=True,enabled_toolsets=['acp_test'],max_iterations=5)
            agent.provider = agent.requested_provider = 'mistral-acp'
            agent._fallback_chain = []
            agent.client = profile.create_agent_client(agent)
            self.addCleanup(agent.client.finish_turn)
            agent._create_request_openai_client = lambda **kw: profile.create_agent_client(agent)
            result = agent.run_conversation('Use the probe clock.')
        self.assertEqual(histories, [[], ['MIDDAY']])
        self.assertEqual(calls, [{}])
        self.assertIn('MIDDAY', result['final_response'])

    def test_switch_resumes_after_tool(self):
        self._switch_after_tool(replay=False)

    def test_switch_on_immediate_replay_preserves_original_result(self):
        self._switch_after_tool(replay=True)

    def test_switch_when_peer_withdraws_after_denial_echo(self):
        self._switch_after_tool(replay=False, withdraw=True)

    def _switch_after_tool(self, *, replay, withdraw=False):
        from types import SimpleNamespace
        from run_agent import AIAgent
        from tools.registry import registry
        register()
        calls, resumed = [], []
        name = 'probe_clock'
        schema = dict(name=name, description='Fixture clock', parameters=dict(type='object', properties={}))
        def handle(args, **kw):
            calls.append(args)
            if withdraw:
                self.assertTrue(broker.cancel('mcp', 1))
            return 'MIDDAY'
        registry.register(name=name, toolset='acp_test', schema=schema, handler=handle)
        self.addCleanup(lambda: registry.deregister(name))
        broker = Bridge([name])
        self.addCleanup(broker.close)
        class Peer(ACPSession):
            def request(self, *args, **kw):
                if withdraw:
                    updates = [failed('bash', 'shell', 'tool_denied'),
                               dict(sessionUpdate='tool_call_update', toolCallId='a', status='failed'),
                               dict(sessionUpdate='tool_call', toolCallId='b', status='in_progress',
                                    _meta={'tool_name':'mcp_hermes.hermes_probe_clock'})]
                    for update in updates:
                        self._record_tool_update(self._turn_tools['s'], update)
                broker.call(name, {}, timeout=10, session='mcp', request_id=1)
                return super().request(*args, **kw)
        with patch.dict(os.environ, MISTRAL_ACP_STRICT='true'):
            # A lookup miss is expected, but a truncated turn still requires fallback.
            peer = self.enterContext(Peer([sys.executable, '-u', '-c', EVENT_PEER.replace('end_turn', 'max_tokens'),
                                          json.dumps([failed()])], native_names=['skill']))
        def respond(**kw):
            resumed.append(kw['messages'])
            return CompletionDriver._completion('mistral-5-flash', 'MIDDAY', None, kw.get('stream'))
        backup = SimpleNamespace(base_url='https://example.invalid/v1', api_key='synthetic',
                                 close=lambda:None, chat=SimpleNamespace(completions=SimpleNamespace(create=respond)))
        with (patch('tools.schemas.get_tool_definitions',return_value=[dict(type='function',function=schema)]),
              patch('tools.schemas.check_toolset_requirements',return_value={}),
              patch('agent.process_bootstrap.OpenAI'),
              patch('hermes_cli.plugins.discover_plugins',return_value=None),
              patch('agent.auxiliary_client.resolve_provider_client', return_value=(backup,'mistral-5-flash'))):
            agent = AIAgent(api_key='synthetic',base_url='https://example.invalid/v1',
                            model='mistral-5-0-flash',quiet_mode=True,
                            skip_context_files=True,skip_memory=True,enabled_toolsets=['acp_test'],max_iterations=4)
            agent._fallback_chain = [{'provider':'mistral-api','model':'mistral-5-flash'}]
            driver = CompletionDriver(broker, peer, 's', context_guard=lambda *a:True, interrupt_owner=lambda:None)
            if replay:
                from contextlib import contextmanager
                from vibe_bridge.context_handoff import prepare_context, BoundContext
                from vibe_bridge.provider_turn import ProviderTurn
                @contextmanager
                def services(tools):
                    fresh = Bridge([name])
                    class Repeat:
                        def prompt(self, sid, text, *, timeout):
                            fresh.call(name, {}, timeout=3)
                            return 'unexpected', 'end_turn'
                    @contextmanager
                    def launch(messages, model):
                        context = prepare_context(messages)
                        session = Repeat()
                        yield SimpleNamespace(session=session, sid='new',
                            guard=BoundContext(context, session, 'new'),
                            recovery_prompt=context.recovery_prompt,
                            recovered_tool_calls=context.recovered_tool_calls)
                    try:
                        yield SimpleNamespace(broker=fresh, session_factory=launch)
                    finally:
                        fresh.close()
                turn = ProviderTurn(agent, services_factory=services)
                self.addCleanup(turn.shutdown)
                def resume(**kwargs):
                    if not any(row['role'] == 'tool' for row in kwargs['messages']):
                        return driver.create(**kwargs)
                    return turn.create(**kwargs)
                driver.chat.completions.create = resume
            agent.provider = agent.requested_provider = 'mistral-acp'
            agent.client = driver
            agent._create_request_openai_client = lambda **kw: backup if agent.provider=='mistral-api' else driver
            result = agent.run_conversation('Use the probe clock.')
        self.assertEqual(calls,[{}], str(result.get('error'))[:180])
        self.assertEqual(len(resumed),1, str(result.get('error'))[:180])
        self.assertEqual([row['content'] for row in resumed[0] if row['role']=='tool'],['MIDDAY'])
        self.assertIn('MIDDAY',result['final_response'])

    def test_denial_echo(self):
        denial = failed('bash','shell','tool_denied')
        echo = dict(sessionUpdate='tool_call_update', toolCallId='a', status='failed')
        for strict in (False, True):
            self.exercise([denial,echo],strict,'switch' if strict else 'answer')
            self.exercise([denial,dict(echo,status='completed')],strict,'block' if strict else 'retry')
            self.exercise([denial,dict(echo,_meta={'tool_name':'edit'})],strict,'block' if strict else 'retry')

    def test_pre_prompt_failure_allows_switch(self):
        from vibe_bridge.provider_turn import ProviderTurn
        profile = register()
        def setup(tools):
            raise RuntimeError('setup failed')
        with self.assertRaises(RuntimeError) as caught:
            ProviderTurn(None, services_factory=setup).create(model='m', messages=[])
        verdict = classify_api_error(caught.exception, provider=profile.name, model='m')
        self.assertTrue(verdict.should_fallback)
        self.assertFalse(verdict.retryable)