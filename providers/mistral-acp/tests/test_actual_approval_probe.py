"""Scratch end-to-end MCP/real Hermes command approval, with a fake terminal backend.

The dangerous-looking command below is test DATA only. env.execute is a fake
that never executes an operating-system command, even when approval is granted.
"""
import contextlib
import http.client
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from vibe_bridge.broker import Bridge
from vibe_bridge.completion_driver import CompletionDriver
from vibe_bridge.mcp_bridge import MCPBridge

COMMAND = 'rm -rf /tmp/synthetic-never-executed'

class FakeMCPClient:
    def __init__(self, port): self.port=port; self.result=None
    def _post(self, payload, session=None):
        conn=http.client.HTTPConnection('127.0.0.1',self.port,timeout=20)
        headers={'Content-Type':'application/json','Authorization':'Bearer scratch-token'}
        if session: headers['Mcp-Session-Id']=session
        conn.request('POST','/mcp',json.dumps(payload),headers)
        response=conn.getresponse(); session=response.getheader('Mcp-Session-Id')
        value=json.loads(response.read()); conn.close()
        return session,value
    def prompt(self, sid, text, *, timeout):
        session,_=self._post({'jsonrpc':'2.0','id':1,'method':'initialize','params':{}})
        _,self.result=self._post({'jsonrpc':'2.0','id':2,'method':'tools/call','params':{'name':'terminal','arguments':{'command':COMMAND}}},session)
        return 'tool result received','end_turn'

class DirectScratchClient:
    """Synthetic standard Hermes model response; no Vibe/MCP/bridge path."""
    def __init__(self):
        self.count=0
        self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
    def create(self, *, model, messages, stream=False, **kwargs):
        self.count+=1
        if self.count==1:
            tool=SimpleNamespace(id='ABC123xyz',type='function',function=SimpleNamespace(name='terminal',arguments=json.dumps({'command':COMMAND})))
            return CompletionDriver._completion(model,None,[tool],stream)
        return CompletionDriver._completion(model,'tool result received',None,stream)

class ApprovalThroughBridge(unittest.TestCase):
    def run_choice(self, choice, *, interrupt_during_prompt=False, direct=False):
        from run_agent import AIAgent
        from tools.terminal_tool import TERMINAL_SCHEMA
        seen=[]; ran=[]
        def callback(command, description, **kwargs):
            seen.append(command)
            if interrupt_during_prompt:
                import threading
                stop = threading.Thread(target=lambda: agent.interrupt(hard_cancel=True))
                stop.start(); stop.join(5)
                if stop.is_alive():
                    raise RuntimeError('interrupt did not complete')
            return choice
        def fake_run(command, *args, **kwargs):
            ran.append(command)
            return {'output':'simulated backend','exit_code':0}
        broker=Bridge(['terminal']); self.addCleanup(broker.close)
        server=MCPBridge(broker,[{'name':'terminal','description':'scratch terminal','inputSchema':TERMINAL_SCHEMA['parameters']}],token='scratch-token',timeout=20)
        server.start(); self.addCleanup(server.close)
        client=FakeMCPClient(server.port)
        driver=DirectScratchClient() if direct else CompletionDriver(broker,client,'scratch',timeout=20)
        env=SimpleNamespace(cwd='/tmp',host_cwd=None,execute=fake_run)
        plan=SimpleNamespace(env_type='local', cwd='/tmp', effective_task_id='scratch',config={},effective_timeout=5,
                             auto_background_command=None,promoted_from_foreground_timeout=None,host_cwd=None)
        def tool_definition(*args, **kwargs): return [{'type':'function','function':TERMINAL_SCHEMA}]
        with patch.dict(os.environ,{'HERMES_INTERACTIVE':'1'},clear=False), \
             patch('approval.context._get_approval_mode',return_value='manual'), \
             patch('tools.terminal_tool._get_approval_callback',return_value=callback), \
             patch('tools.terminal_tool._plan_execution',return_value=plan), \
             patch('tools.terminal_tool._acquire_env',return_value=env), \
             patch('tools.terminal_tool._call_in_flight',side_effect=lambda *a, **k: contextlib.nullcontext()), \
             patch('tools.terminal_tool._pre_exec_block',return_value=None), \
             patch('tools.terminal_tool.finalize_foreground_result',return_value=json.dumps({'output':'simulated backend','exit_code':0})), \
             patch('tools.schemas.get_tool_definitions',side_effect=tool_definition), \
             patch('tools.schemas.check_toolset_requirements',return_value={}), \
             patch('agent.process_bootstrap.OpenAI'), \
             patch('hermes_cli.plugins.discover_plugins',return_value=None):
            agent=AIAgent(api_key='synthetic',base_url='https://example.invalid/v1',model='mistral-5-0-flash',
                          quiet_mode=True,skip_context_files=True,skip_memory=True,enabled_toolsets=['terminal'],max_iterations=3)
            if not direct:
                driver._interrupt_owner=lambda:agent.interrupt(hard_cancel=True)
                driver._context_guard=lambda *args:True  # Synthetic approval-only test.
            agent.client=driver; agent._create_request_openai_client=lambda **kw:driver
            result=agent.run_conversation('Run the synthetic terminal approval test.')
        return seen,ran,client.result,result

    def test_deny_blocks_before_fake_terminal_backend(self):
        seen,ran,reply,result=self.run_choice('deny')
        self.assertEqual(seen,[COMMAND]); self.assertEqual(ran,[])
        self.assertIn('denied',json.dumps(reply).lower())
        self.assertEqual(result.get('final_response'),'tool result received')

    def test_approve_once_reaches_fake_terminal_backend_once(self):
        seen,ran,reply,result=self.run_choice('once')
        self.assertEqual(seen,[COMMAND]); self.assertEqual(ran,[COMMAND])
        self.assertIn('simulated backend',json.dumps(reply))
        self.assertEqual(result.get('final_response'),'tool result received')

    def test_baseline_direct_hermes_has_same_stop_then_approve_behavior(self):
        seen,ran,reply,result=self.run_choice('once',interrupt_during_prompt=True,direct=True)
        self.assertEqual(seen,[COMMAND]); self.assertEqual(ran,[COMMAND])

    @unittest.expectedFailure
    def test_hard_stop_during_approval_does_not_dispatch_after_late_approve(self):
        seen,ran,reply,result=self.run_choice('once',interrupt_during_prompt=True)
        self.assertEqual(seen,[COMMAND]); self.assertEqual(ran,[])

    def test_cancel_does_not_reach_fake_terminal_backend(self):
        seen,ran,reply,result=self.run_choice('cancelled')
        self.assertEqual(seen,[COMMAND]); self.assertEqual(ran,[])
        self.assertEqual(result.get('final_response'),'tool result received')
