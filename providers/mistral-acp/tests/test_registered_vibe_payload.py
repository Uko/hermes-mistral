"""Registered provider -> real local Vibe ACP -> synthetic HTTP model."""
import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import vibe
except ImportError:
    vibe=None

@unittest.skipUnless(vibe and os.environ.get('VIBE_PATCHED_RUNTIME')=='1','requires pinned Vibe and candidate Hermes runtime')
class RegisteredVibePayload(unittest.TestCase):
    def test_registered_provider_delivers_native_roles_to_real_vibe(self):
        from run_agent import AIAgent
        from providers import get_provider_profile
        from vibe_bridge import provider_profile
        expected_root=os.environ.get('VIBE_EXPECT_WHEEL_ROOT')
        if expected_root:
            self.assertTrue(Path(provider_profile.__file__).resolve().is_relative_to(Path(expected_root).resolve()))
        from vibe_bridge.acp_session import ACPSession
        from vibe_bridge.broker import Bridge
        from vibe_bridge.container_runner import prepare_vibe_home
        from vibe_bridge.context_handoff import prepare_context, BoundContext
        from vibe_bridge.vibe_import import import_history
        from vibe.core.config.models import SessionLoggingConfig
        captured=queue.Queue()
        class FakeProvider(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_POST(self):
                captured.put(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                common={'id':'fake','object':'chat.completion.chunk','created':1,'model':'synthetic'}
                rows=[{**common,'choices':[{'index':0,'delta':{'role':'assistant','content':'SYNTHETIC_REPLY'},'finish_reason':None}]},
                      {**common,'choices':[{'index':0,'delta':{},'finish_reason':'stop'}]},
                      {**common,'choices':[],'usage':{'prompt_tokens':10,'completion_tokens':1,'total_tokens':11}}]
                payload=''.join('data: '+json.dumps(r)+'\n\n' for r in rows)+'data: [DONE]\n\n'
                data=payload.encode(); self.send_response(200); self.send_header('Content-Type','text/event-stream'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
        server=ThreadingHTTPServer(('127.0.0.1',0),FakeProvider)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close); self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); home=root/'vibe'; home.mkdir(); work=root/'work'; work.mkdir()
            @contextmanager
            def services(tools,**kwargs):
                broker=Bridge([t['name'] for t in tools])
                @contextmanager
                def launch(rows,model):
                    context=prepare_context(rows)
                    prompt=root/'prompt'; prompt.write_text(context.system)
                    prepare_vibe_home(home,[],system_prompt_file=prompt)
                    with (home/'config.toml').open('a') as f:
                        f.write('\nactive_model = "synthetic"\n[[providers]]\nname = "synthetic"\napi_base = "http://127.0.0.1:%d/v1"\napi_key_env_var = "SYNTHETIC_API_KEY"\n[[models]]\nname = "synthetic"\nalias = "synthetic"\nprovider = "synthetic"\n' % server.server_port)
                    sid=asyncio.run(import_history(context.history,source_session_id='registered-payload',cwd=str(work),save_dir=SessionLoggingConfig().save_dir))
                    command=['env','-i','HOME='+str(root),'VIBE_HOME='+str(home),'PATH=/usr/bin:/bin','SYNTHETIC_API_KEY=synthetic','VIBE_ENABLE_TELEMETRY=false','NO_PROXY=*','PYTHONPATH='+str(Path(__file__).resolve().parent.parent),sys.executable,'-m','vibe.acp.entrypoint']
                    with ACPSession(command) as session:
                        session.initialize(); session.load(str(work),sid,[]); session.select_option(sid,'agent','hermes'); session.select_model(sid,model)
                        yield SimpleNamespace(session=session,sid=sid,guard=BoundContext(context,session,sid))
                try: yield SimpleNamespace(broker=broker,session_factory=launch)
                finally: broker.close()
            history=[{'role':'user','content':'SYNTHETIC_OLD_USER'}, {'role':'assistant','content':'SYNTHETIC_OLD_ASSISTANT'}]
            provider_profile.register()
            self.assertIsInstance(get_provider_profile('mistral-vibe-bridge'),provider_profile.VibeBridgeProfile)
            with patch.dict(os.environ,{'VIBE_HOME':str(home)}),patch.object(provider_profile,'load_settings',return_value={'vibe':'/unused','python':'/unused'}),patch.object(provider_profile,'turn_services',side_effect=services),patch('tools.schemas.get_tool_definitions',return_value=[]),patch('tools.schemas.check_toolset_requirements',return_value={}),patch('hermes_cli.plugins.discover_plugins',return_value=None):
                agent=AIAgent(provider='mistral-vibe-bridge',api_key='synthetic',base_url='https://vibe-bridge.invalid/v1',model='synthetic',quiet_mode=True,skip_context_files=True,skip_memory=True,enabled_toolsets=[],max_iterations=3)
                result=agent.run_conversation('SYNTHETIC_LATEST_USER',system_message='SYNTHETIC_SYSTEM_IDENTITY',conversation_history=history)
            self.assertIn('SYNTHETIC_REPLY',result.get('final_response',''))
            self.assertEqual(agent.session_prompt_tokens,10)
            self.assertEqual(agent.session_completion_tokens,1)
            messages=captured.get(timeout=3)['messages']
            for role,marker in [('system','SYNTHETIC_SYSTEM_IDENTITY'),('user','SYNTHETIC_OLD_USER'),('assistant','SYNTHETIC_OLD_ASSISTANT'),('user','SYNTHETIC_LATEST_USER')]:
                self.assertTrue(any(row.get('role')==role and marker in repr(row) for row in messages))
