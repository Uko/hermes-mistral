"""Real Vibe ACP with a localhost synthetic model; no live inference."""
import asyncio
import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

try:
    import vibe
except ImportError:
    vibe = None

PNG='iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/aZkAAAAASUVORK5CYII='

def content(text):
    import base64, struct, zlib
    pixel = b'\xff\x00\x00' if text == 'OLD_USER' else b'\x00\x00\xff'
    def chunk(kind, data):
        return struct.pack('!I',len(data))+kind+data+struct.pack('!I',zlib.crc32(kind+data))
    data=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',1,1,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(b'\0'+pixel))+chunk(b'IEND',b'')
    return [{'type':'text','text':text},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(data).decode()}}]

@unittest.skipUnless(vibe, 'requires pinned Vibe interpreter')
class ImageModelPayload(unittest.TestCase):
    def test_current_and_imported_images_arrive_at_model(self):
        from vibe_bridge.acp_session import ACPSession
        from vibe_bridge.container_runner import prepare_vibe_home
        from vibe_bridge.vibe_import import import_history
        from vibe_bridge.context_handoff import prepare_context, BoundContext
        from vibe_bridge.lazy_driver import LazyContextDriver
        from vibe_bridge.broker import Bridge
        from vibe.core.config.models import SessionLoggingConfig
        captured=queue.Queue()
        class Provider(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_POST(self):
                captured.put(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                common={'id':'synthetic','object':'chat.completion.chunk','created':1,'model':'synthetic'}
                events=[{**common,'choices':[{'index':0,'delta':{'role':'assistant','content':'OK'},'finish_reason':None}]},{**common,'choices':[{'index':0,'delta':{},'finish_reason':'stop'}]},{**common,'choices':[],'usage':{'prompt_tokens':10,'completion_tokens':1,'total_tokens':11}}]
                payload=(''.join('data: '+json.dumps(event)+'\n\n' for event in events)+'data: [DONE]\n\n').encode()
                self.send_response(200); self.send_header('Content-Type','text/event-stream'); self.send_header('Content-Length',str(len(payload))); self.end_headers(); self.wfile.write(payload)
        server=ThreadingHTTPServer(('127.0.0.1',0),Provider)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close); self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); home=root/'vibe'; home.mkdir(); work=root/'work'; work.mkdir()
            with patch.dict(os.environ,{'VIBE_HOME':str(home)}):
                @contextmanager
                def launch(rows,model):
                    context=prepare_context(rows)
                    prompt=root/'prompt'; prompt.write_text(context.system)
                    prepare_vibe_home(home,[],system_prompt_file=prompt)
                    with (home/'config.toml').open('a') as f:
                        f.write('\nactive_model = "synthetic"\n[[providers]]\nname = "synthetic"\napi_base = "http://127.0.0.1:%d/v1"\napi_key_env_var = "SYNTHETIC_API_KEY"\n[[models]]\nname = "synthetic"\nalias = "synthetic"\nprovider = "synthetic"\nsupports_images = true\n' % server.server_port)
                    sid=asyncio.run(import_history(context.history,source_session_id='image-probe',cwd=str(work),save_dir=SessionLoggingConfig().save_dir))
                    env=['env','-i','HOME='+str(root),'VIBE_HOME='+str(home),'PATH=/usr/bin:/bin','SYNTHETIC_API_KEY=synthetic-not-real','VIBE_ENABLE_TELEMETRY=false','NO_PROXY=*','PYTHONPATH='+str(Path(__file__).resolve().parent.parent)]
                    with ACPSession(env+[sys.executable,'-m','vibe.acp.entrypoint']) as session:
                        session.initialize(); session.load(str(work),sid,[]); session.select_option(sid,'agent','hermes'); session.select_model(sid,model)
                        yield SimpleNamespace(session=session,sid=sid,guard=BoundContext(context,session,sid))
                broker=Bridge([]); driver=LazyContextDriver(broker,launch,timeout=25,interrupt_owner=lambda:None)
                try:
                    rows=[{'role':'system','content':'SYSTEM_IDENTITY'},{'role':'user','content':content('OLD_USER')},{'role':'assistant','content':'OLD_ASSISTANT'},{'role':'user','content':content('CURRENT_USER')}]
                    self.assertEqual(driver.create(model='synthetic',messages=rows).choices[0].message.content,'OK')
                    messages=captured.get(timeout=3)['messages']
                    for marker in ('OLD_USER','CURRENT_USER'):
                        matching=[m for m in messages if m.get('role')=='user' and marker in repr(m)]
                        self.assertEqual(len(matching),1)
                        self.assertIn(content(marker)[1]['image_url']['url'],repr(matching[0]))
                    self.assertTrue(any(m.get('role')=='system' and 'SYSTEM_IDENTITY' in repr(m) for m in messages))
                    self.assertTrue(any(m.get('role')=='assistant' and 'OLD_ASSISTANT' in repr(m) for m in messages))
                finally:
                    driver.shutdown(); broker.close()
