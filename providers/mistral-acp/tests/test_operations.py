import inspect
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent.error_classifier import classify_api_error
from agent.turn_api_error import settle_unrecovered_error
from vibe_bridge.acp_session import ACPSession
from vibe_bridge.broker import Bridge
from vibe_bridge.clean_no_tool import CleanNoToolClient
from vibe_bridge.provider_profile import VibeBridgeProfile


class Operations(unittest.TestCase):
    @patch.dict(os.environ, MISTRAL_ACP_STRICT='true')
    def test_empty_end_turn_is_a_provider_failure(self):
        self._empty_end_turn_is_a_provider_failure(strict=True)

    @patch.dict(os.environ, MISTRAL_ACP_STRICT='false')
    def test_permissive_empty_end_turn_is_a_provider_failure(self):
        self._empty_end_turn_is_a_provider_failure(strict=False)

    def _empty_end_turn_is_a_provider_failure(self, strict):
        from vibe_bridge.provider_profile import register
        from vibe_bridge.completion_driver import CompletionDriver, DriverError
        from test_acp_session import EVENT_PEER
        profile = register()
        for stream in (False, True):
            for events, safe in [('[]', True), ('[{"sessionUpdate":"tool_call","toolCallId":"n"}]', False)]:
                with self.subTest(stream=stream, safe=safe), ACPSession(
                        [sys.executable, '-u', '-c', EVENT_PEER, events]) as session:
                    broker = Bridge([])
                    self.addCleanup(broker.close)
                    driver = CompletionDriver(broker, session, 's', context_guard=lambda *args: True)
                    with self.assertRaises(DriverError) as caught:
                        driver.create(model='m', messages=[{'role':'user','content':'hi'}], stream=stream)
                    verdict = classify_api_error(caught.exception, provider=profile.name, model='m')
                    self.assertEqual(verdict.retryable, not strict)
                    self.assertEqual(verdict.should_fallback, strict and safe)
                    self.assertEqual(verdict.error_context['acp_failure'],
                                     'empty_response' if safe else 'prompt_uncertain')

    @patch.dict(os.environ, MISTRAL_ACP_STRICT='true')
    def test_recovery_boundary(self):
        self._recovery_boundary(strict=True)

    @patch.dict(os.environ, MISTRAL_ACP_STRICT='false')
    def test_permissive_recovery_boundary(self):
        self._recovery_boundary(strict=False)

    def _recovery_boundary(self, strict):
        from vibe_bridge.provider_profile import register
        profile = register()
        @contextmanager
        def services(tools, **kwargs):
            broker = Bridge([])
            @contextmanager
            def launch(rows, model):
                with ACPSession([sys.executable, '-c', 'import sys;sys.stdin.readline()']) as session:
                    if phase == 'setup_transport':
                        session.initialize()
                    yield SimpleNamespace(session=session, sid='s', guard=lambda *args: True)
            try:
                yield SimpleNamespace(broker=broker, session_factory=launch)
            finally:
                broker.close()

        with patch.object(VibeBridgeProfile,'resolve_api_key_secret',return_value=('synthetic','test')), \
                patch('vibe_bridge.provider_profile.load_settings',return_value={}), \
                patch.object(CleanNoToolClient,'_services',side_effect=services):
            for phase, text in [('prompt_uncertain','hello'), ('setup_transport','hello'), ('rejected','/help')]:
                with self.subTest(phase=phase):
                    client = profile.create_client()
                    with self.assertRaises(RuntimeError) as caught:
                        client.create(model='m', messages=[{'role':'user','content':text}])
                    exc = caught.exception
                    verdict = classify_api_error(exc, provider=profile.name, model='m')
                    self.assertEqual(getattr(exc, 'acp_failure', None), phase, type(exc).__name__)
                    self.assertEqual(verdict.error_context.get('acp_failure'), phase, verdict.reason)
                    self.assertEqual(verdict.retryable, phase == 'setup_transport' or
                                     (not strict and phase == 'prompt_uncertain'))
                    self.assertEqual(verdict.should_fallback, phase == 'setup_transport')
                    if strict and phase == 'prompt_uncertain':
                        from agent.turn_failure_copy import nonretryable_copy
                        copy = nonretryable_copy(verdict, provider=profile.name, model='m', summary=str(exc))
                        self.assertIn('could not confirm', copy)
                        self.assertNotIn('rejected', copy)
                        self.assertIn('ACPTransportError', str(exc))
                    if not verdict.retryable:
                        agent = Mock(provider=profile.name, model='m')
                        args = dict.fromkeys(inspect.signature(settle_unrecovered_error).parameters)
                        args.update(agent=agent, api_error=exc, classified=verdict, messages=[],
                                    _retry=SimpleNamespace(provider_stale_refresh_attempted=True))
                        with patch('agent.turn_api_error.nonretryable_client_error_result',return_value={}), \
                                patch('agent.turn_api_error.settle_delivered_partial',return_value=None):
                            self.assertEqual(settle_unrecovered_error(**args).action,'return')
                        agent._try_activate_fallback.assert_not_called()
    @patch.dict(os.environ, MISTRAL_ACP_STRICT='false')
    def test_retry_after_tool(self):
        self._rpc_after_tool(strict=False)

    @patch.dict(os.environ, MISTRAL_ACP_STRICT='true')
    def test_internal_rpc_failure_after_tool(self):
        self._rpc_after_tool(strict=True)

    def _rpc_after_tool(self, strict):
        from vibe_bridge.provider_profile import register
        from vibe_bridge.completion_driver import CompletionDriver, DriverError
        profile = register()
        script = """
import json, sys
r = json.loads(sys.stdin.readline())
if sys.argv[1] == 'native':
    update = dict(sessionUpdate='tool_call', toolCallId='n', _meta=dict(tool_name='bash'))
    print(json.dumps(dict(method='session/update', params=dict(sessionId='s', update=update))))
code = -32800 if sys.argv[1] == 'cancel' else -32603
print(json.dumps(dict(jsonrpc='2.0', id=r['id'], error=dict(code=code, message='PRIVATE_DATA'))), flush=True)
"""
        for scenario in ('clean', 'native', 'cancel', 'altered', 'missing', 'cancelled_tool'):
            with self.subTest(scenario=scenario):
                broker = Bridge(['clock'])
                self.addCleanup(broker.close)
                results = []
                class Session(ACPSession):
                    def request(self, *args, **kwargs):
                        results.append(broker.call('clock', {}, timeout=5))
                        if scenario == 'cancelled_tool':
                            broker.cancel('session', 99)
                        return super().request(*args, **kwargs)
                with Session([sys.executable, '-c', script, scenario]) as session:
                    driver = CompletionDriver(broker, session, 's', interrupt_owner=lambda: None,
                                              context_guard=lambda *args: True)
                    rows = [{'role': 'user', 'content': 'time?'}]
                    first = driver.create(model='m', messages=rows)
                    call = first.choices[0].message.tool_calls[0]
                    if scenario != 'missing':
                        rows.append({'role': 'assistant', 'tool_calls': [{'id': call.id, 'type': 'function',
                            'function': {'name': 'other' if scenario == 'altered' else 'clock', 'arguments': '{}'}}]})
                    rows.append({'role': 'tool', 'tool_call_id': call.id, 'content': 'noon'})
                    with self.assertRaises(DriverError) as caught:
                        driver.create(model='m', messages=rows)
                self.assertEqual(results, ['noon'])
                exc = caught.exception
                verdict = classify_api_error(exc, provider=profile.name, model='m')
                self.assertEqual(verdict.retryable, not strict and scenario not in ('cancel', 'cancelled_tool'))
                self.assertNotIn('PRIVATE_DATA', str(exc) + str(verdict))
                self.assertEqual(verdict.should_fallback, strict and scenario == 'clean')
                self.assertIn('-32800' if scenario == 'cancel' else '-32603', str(exc))
                if scenario == 'native':
                    self.assertIn('unsafe_tool', str(exc))
                if scenario == 'cancelled_tool':
                    self.assertIn('broker_interrupted', str(exc))
                if scenario == 'missing':
                    self.assertIn('incomplete_history', str(exc))
                if strict and scenario == 'clean':
                    agent = Mock(provider=profile.name, model='m')
                    args = dict.fromkeys(inspect.signature(settle_unrecovered_error).parameters)
                    retry = SimpleNamespace(provider_stale_refresh_attempted=True)
                    args.update(agent=agent, api_error=exc, classified=verdict, messages=rows,
                                api_messages=rows, _retry=retry)
                    self.assertEqual(settle_unrecovered_error(**args).action, 'break')
                    agent._try_activate_fallback.assert_called_once()
                    self.assertTrue(retry.restart_with_rebuilt_messages)
                    self.assertEqual(rows[-1]['content'], 'noon')

    def test_timing_and_stderr_tail(self):
        script = """
import sys,json
for i in range(400): print('noise',file=sys.stderr)
print('HistoryError: PRIVATE_DATA',file=sys.stderr)
r=json.loads(sys.stdin.readline())
print(json.dumps(dict(method='session/update',params=dict(sessionId='sid',update=dict(sessionUpdate='agent_message_chunk',content=dict(type='text',text='PRIVATE_DATA'))))))
print(json.dumps(dict(id=r['id'],result=dict(stopReason='end_turn'))),flush=True)
"""
        with ACPSession([sys.executable,'-c',script]) as session:
            session.prompt('sid','PRIVATE_DATA',timeout=5)
        events = session._diagnostics.path.read_text().splitlines()
        self.assertLessEqual(len(events), 256)
        self.assertIn('HistoryError',events[-1])
        self.assertNotIn('PRIVATE_DATA',str(events))
        timing = session.timings
        self.assertGreaterEqual(timing['ttft_ms'],0)
        self.assertGreaterEqual(timing['prompt_ms'],timing['ttft_ms'])
        self.assertGreaterEqual(timing['setup_ms'],0)
        self.assertGreaterEqual(timing['cleanup_ms'],0)
        self.assertNotIn('PRIVATE_DATA',str(timing))
    def test_exited_leader_does_not_leave_pipe_holders(self):
        import time
        # An orphan inheriting stdout/stderr prevents reader shutdown.
        code = "import subprocess,sys;subprocess.Popen([sys.executable,'-c','import time;time.sleep(6)'])"
        with ACPSession([sys.executable,'-c',code]) as session:
            session._proc.wait(timeout=4)
            start = time.monotonic()
        self.assertLess(time.monotonic()-start,3)
        self.assertFalse(session._reader.is_alive())
        self.assertFalse(session._stderr_reader.is_alive())
    def test_crashed_turn_swept_but_live_turn_preserved(self):
        import subprocess
        from vibe_bridge.provider_services import turn_services
        code = """
import os, sys
from pathlib import Path
from unittest.mock import patch
from vibe_bridge.provider_services import turn_services
with patch('vibe_bridge.native_catalog.discover_native_tools',return_value=set()):
    with turn_services([],credential_resolver=lambda:'synthetic',scratch=sys.argv[1],project=os.getcwd(),vibe='/v',python='/p'):
        os._exit(0)
"""
        with tempfile.TemporaryDirectory(prefix='v') as tmp, \
                patch('vibe_bridge.native_catalog.discover_native_tools',return_value=set()):
            other = Path(tmp)/'v-unrelated'
            other.mkdir()
            def turn():
                return turn_services([],credential_resolver=lambda:'synthetic',scratch=tmp,
                                     project=os.getcwd(),vibe='/v',python='/p')
            subprocess.run([sys.executable,'-B','-c',code,tmp],check=True,timeout=15)
            stale, = Path(tmp).glob('*/credential')
            with turn() as services:
                self.assertFalse(stale.parent.exists())
                active, = Path(tmp).glob('*/credential')
                rows = [{'role':'system','content':'test'}, {'role':'user','content':'go'}]
                def fake_argv(**kwargs):
                    for name in ('history_file','system_prompt_file'):
                        self.assertTrue(Path(kwargs[name]).is_relative_to(active.parent))
                    return [sys.executable,str(Path(__file__).with_name('fake_acp.py')),'with-import']
                with patch('vibe_bridge.context_session.docker_argv',side_effect=fake_argv):
                    with services.session_factory(rows,'synthetic'):
                        pass
                with turn():
                    self.assertTrue(active.exists())
            self.assertEqual(list(Path(tmp).iterdir()),[other])
    def test_bootstrap_crash_wakes_import_waiter(self):
        import time
        from vibe_bridge.acp_session import ACPError
        with ACPSession([sys.executable,'-c','raise SystemExit(1)']) as session:
            start = time.monotonic()
            with self.assertRaises(ACPError):
                session.wait_imported_session(timeout=4)
            self.assertLess(time.monotonic()-start,2)
    def test_runner_eof_reaps_unresponsive_inner_client(self):
        import subprocess
        # Exercise the actual runner pipes with a synthetic child, no Vibe edits.
        program = r"""
import asyncio, sys
from unittest.mock import patch, AsyncMock, Mock
from vibe_bridge import container_runner as runner
spawn = asyncio.create_subprocess_exec
async def fake_child(*args, **kwargs):
    return await spawn(sys.executable,'-u','-c',
        'import sys,signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);sys.stdin.read();time.sleep(15)',
        stdin=kwargs['stdin'],stdout=kwargs['stdout'],stderr=kwargs['stderr'])
relay = Mock(start=AsyncMock(),close=AsyncMock())
with patch.object(runner.importlib.metadata,'version',return_value='3.2.7'), \
     patch.object(runner,'LocalRelay',return_value=relay), \
     patch.object(runner,'prepare_vibe_home'), patch.object(runner.Path,'mkdir'), \
     patch.object(runner.Path,'is_file',return_value=False), \
     patch.object(runner.Path,'read_text',return_value='synthetic'), \
     patch.object(asyncio,'create_subprocess_exec',side_effect=fake_child):
    print(asyncio.run(runner.run()))
"""
        import signal
        with subprocess.Popen([sys.executable,'-B','-c',program],start_new_session=True,
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as child:
            try:
                result,_ = child.communicate('',timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.communicate()
                self.fail('runner remained blocked after EOF')
            self.assertEqual(result.strip(),str(-signal.SIGKILL))
