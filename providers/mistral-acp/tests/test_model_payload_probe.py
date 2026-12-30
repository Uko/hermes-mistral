"""Actual Vibe ACP -> local fake provider; no credentials or live inference."""
import asyncio
import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import vibe
except ImportError:
    vibe=None

@unittest.skipUnless(vibe,'requires pinned Vibe interpreter')
class ModelPayloadProbe(unittest.TestCase):
    def test_imported_history_and_profile_reach_model_payload(self):
        from vibe_bridge.acp_session import ACPSession
        from vibe_bridge.container_runner import prepare_vibe_home
        from vibe_bridge.vibe_import import import_history
        from vibe_bridge.context_handoff import prepare_context, BoundContext
        from vibe_bridge.lazy_driver import LazyContextDriver
        from vibe_bridge.broker import Bridge
        captured=queue.Queue()
        class FakeProvider(BaseHTTPRequestHandler):
            def log_message(self,*a): pass
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                captured.put(body)
                chunk={'id':'synthetic','object':'chat.completion.chunk','created':1,'model':'synthetic','choices':[{'index':0,'delta':{'role':'assistant','content':'SYNTHETIC_REPLY'},'finish_reason':None}]}
                final={'id':'synthetic','object':'chat.completion.chunk','created':1,'model':'synthetic','choices':[{'index':0,'delta':{},'finish_reason':'stop'}]}
                usage={'id':'synthetic','object':'chat.completion.chunk','created':1,'model':'synthetic','choices':[],'usage':{'prompt_tokens':10,'completion_tokens':1,'total_tokens':11}}
                payload=('data: '+json.dumps(chunk)+'\n\n'+'data: '+json.dumps(final)+'\n\n'+'data: '+json.dumps(usage)+'\n\n'+'data: [DONE]\n\n').encode()
                self.send_response(200); self.send_header('Content-Type','text/event-stream'); self.send_header('Content-Length',str(len(payload))); self.end_headers(); self.wfile.write(payload)
        server=ThreadingHTTPServer(('127.0.0.1',0),FakeProvider)
        thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        self.addCleanup(server.server_close); self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); home=root/'vibe'; home.mkdir(); work=root/'work'; work.mkdir()
            prior_home=os.environ.get('VIBE_HOME')
            self.addCleanup(lambda: os.environ.pop('VIBE_HOME',None) if prior_home is None else os.environ.__setitem__('VIBE_HOME',prior_home))
            os.environ['VIBE_HOME']=str(home)
            from vibe.core.config.models import SessionLoggingConfig
            history=[{'role':'user','content':'SYNTHETIC_OLD_USER'},
                     {'role':'assistant','content':None,'tool_calls':[{'id':'call123xy','type':'function','function':{'name':'clock','arguments':'{"zone":"UTC"}'}}]},
                     {'role':'tool','tool_call_id':'call123xy','content':'SYNTHETIC_TOOL_RESULT'},
                     {'role':'assistant','content':'SYNTHETIC_OLD_ASSISTANT'}]
            from contextlib import contextmanager
            from types import SimpleNamespace
            @contextmanager
            def launch(rows,model):
                context=prepare_context(rows)
                prompt=root/'prompt'; prompt.write_text(context.system)
                prepare_vibe_home(home,[],system_prompt_file=prompt)
                with (home/'config.toml').open('a') as f:
                    f.write('\nactive_model = "synthetic"\n[[providers]]\nname = "synthetic"\napi_base = "http://127.0.0.1:%d/v1"\napi_key_env_var = "SYNTHETIC_API_KEY"\n[[models]]\nname = "synthetic"\nalias = "synthetic"\nprovider = "synthetic"\n' % server.server_port)
                sid=asyncio.run(import_history(context.history,source_session_id='payload-probe',cwd=str(work),save_dir=SessionLoggingConfig().save_dir))
                env=['env','-i','HOME='+str(root),'VIBE_HOME='+str(home),'PATH=/usr/bin:/bin','SYNTHETIC_API_KEY=synthetic-not-real','VIBE_ENABLE_TELEMETRY=false','NO_PROXY=*','PYTHONPATH='+str(Path(__file__).resolve().parent.parent)]
                with ACPSession(env+[sys.executable,'-m','vibe.acp.entrypoint']) as session:
                    session.initialize(); session.load(str(work),sid,[]); session.select_option(sid,'agent','hermes'); session.select_model(sid,model)
                    yield SimpleNamespace(session=session,sid=sid,guard=BoundContext(context,session,sid))
            broker=Bridge([])
            self.addCleanup(broker.close)
            from unittest.mock import patch
            from run_agent import AIAgent
            with patch('tools.schemas.get_tool_definitions',return_value=[]), patch('tools.schemas.check_toolset_requirements',return_value={}), patch('agent.process_bootstrap.OpenAI'), patch('hermes_cli.plugins.discover_plugins',return_value=None):
                agent=AIAgent(api_key='synthetic',base_url='https://example.invalid/v1',model='synthetic',quiet_mode=True,skip_context_files=True,skip_memory=True,enabled_toolsets=[],max_iterations=3)
                driver=LazyContextDriver(broker,launch,timeout=25,interrupt_owner=lambda:agent.interrupt(hard_cancel=True))
                agent.client=driver; agent._create_request_openai_client=lambda **kw:driver
                try:
                    result=agent.run_conversation('SYNTHETIC_LATEST_USER',system_message='SYNTHETIC_SYSTEM_IDENTITY',conversation_history=history)
                finally:
                    driver.shutdown()
            self.assertIn('SYNTHETIC_REPLY',result.get('final_response',''))
            body=captured.get(timeout=3)
            messages=body['messages']
            # An empty import lock makes stock Vibe invent a user plugin switch.
            self.assertEqual([m['content'] for m in messages if m['role']=='user'],
                             ['SYNTHETIC_OLD_USER', 'SYNTHETIC_LATEST_USER'])
            self.assertFalse(any(m['role']=='system' and 'vibe:skill-creator' in repr(m)
                                for m in messages))
            text=repr(messages)
            for marker in ('SYNTHETIC_SYSTEM_IDENTITY','SYNTHETIC_OLD_USER','SYNTHETIC_OLD_ASSISTANT','SYNTHETIC_LATEST_USER'):
                self.assertIn(marker,text)
            self.assertTrue(any(m.get('role')=='system' and 'SYNTHETIC_SYSTEM_IDENTITY' in repr(m) for m in messages))
            self.assertTrue(any(m.get('role')=='user' and 'SYNTHETIC_OLD_USER' in repr(m) for m in messages))
            self.assertTrue(any(m.get('role')=='assistant' and 'SYNTHETIC_OLD_ASSISTANT' in repr(m) for m in messages))
            self.assertTrue(any(m.get('role')=='assistant' and 'call123xy' in repr(m) and 'clock' in repr(m) for m in messages))
            self.assertTrue(any(m.get('role')=='tool' and m.get('tool_call_id')=='call123xy' and 'SYNTHETIC_TOOL_RESULT' in repr(m) for m in messages))
