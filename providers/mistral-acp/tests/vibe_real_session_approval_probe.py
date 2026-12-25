"""Real Vibe container -> MCP -> Hermes terminal approval, no real inference.
The terminal backend is replaced by a recorder and never runs the test command.
"""
import contextlib, http.client, json, os, shutil, subprocess, tempfile, threading, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from vibe_bridge import provider_profile, provider_services, context_session
from vibe_bridge.context_handoff import prepare_context
from tools.terminal_tool import TERMINAL_SCHEMA
from run_agent import AIAgent

COMMAND='rm -rf /tmp/synthetic-never-executed'

class Proxy(BaseHTTPRequestHandler):
    target=None
    stages=0
    tools_calls=0
    def log_message(self,*args): pass
    def do_POST(self):
        raw=self.rfile.read(int(self.headers.get('Content-Length',0)))
        if self.path.startswith('/v1/'):
            self.__class__.stages+=1
            common={'id':'fake','object':'chat.completion.chunk','created':1,'model':'synthetic'}
            if self.__class__.stages==1:
                code='async function main() { return await tools.mcp_hermes.terminal({command:'+json.dumps(COMMAND)+'}); }'
                delta={'role':'assistant','tool_calls':[{'index':0,'id':'abc123450','type':'function','function':{'name':'run_typescript','arguments':json.dumps({'code':code})}}]};finish='tool_calls'
            else:
                delta={'role':'assistant','content':'The approval test completed.'};finish='stop'
            rows=[{**common,'choices':[{'index':0,'delta':delta,'finish_reason':None}]},{**common,'choices':[{'index':0,'delta':{},'finish_reason':finish}]},{**common,'choices':[],'usage':{'prompt_tokens':10,'completion_tokens':1,'total_tokens':11}}]
            data=(''.join('data: '+json.dumps(r)+'\n\n' for r in rows)+'data: [DONE]\n\n').encode()
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data);return
        try:
            body=json.loads(raw)
            if body.get('method')=='tools/call': self.__class__.tools_calls+=1
        except Exception: pass
        c=http.client.HTTPConnection('127.0.0.1',self.__class__.target,timeout=120)
        headers={k:v for k,v in self.headers.items() if k.lower() not in ('host','connection','content-length')}
        c.request('POST',self.path,raw,headers);r=c.getresponse();data=r.read();self.send_response(r.status)
        for k,v in r.getheaders():
            if k.lower() not in ('connection','transfer-encoding','content-length'): self.send_header(k,v)
        self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data);c.close()


def run(choice):
    Proxy.stages=0;Proxy.tools_calls=0
    container_name='vibe-approval-probe-'+uuid.uuid4().hex
    real_argv=context_session.docker_argv
    def named_argv(**kwargs):
        args=real_argv(**kwargs);args[2:2]=['--name',container_name];return args
    server=ThreadingHTTPServer(('127.0.0.1',0),Proxy);threading.Thread(target=server.serve_forever,daemon=True).start()
    actual_routes=provider_services.synchronous_routes
    @contextlib.contextmanager
    def routed(scratch,*,mcp_port):
        Proxy.target=mcp_port
        with actual_routes(scratch,mcp_port=server.server_port) as directory: yield directory
    actual_copy=shutil.copytree
    def staged_copy(src,dst,*args,**kwargs):
        result=actual_copy(src,dst,*args,**kwargs)
        dest=Path(dst)
        if dest.name=='vibe_bridge' and (dest/'container_runner.py').exists():
            f=dest/'container_runner.py';s=f.read_text()
            needle="    history_file=Path('/history')"
            add="    with Path('/tmp/vibe/config.toml').open('a') as f:\n        f.write('\\nactive_model = \\\"synthetic\\\"\\n[[providers]]\\nname = \\\"synthetic\\\"\\napi_base = \\\"http://127.0.0.1:17845/v1\\\"\\napi_key_env_var = \\\"MISTRAL_API_KEY\\\"\\n[[models]]\\nname = \\\"synthetic\\\"\\nalias = \\\"synthetic\\\"\\nprovider = \\\"synthetic\\\"\\n')\n"
            # Ensure the copied runner's generated source contains regular TOML quotes.
            add=add.replace('\\\\\\\"','\\\"')
            if needle not in s: raise RuntimeError('runner layout changed')
            f.write_text(s.replace(needle,add+needle))
        return result
    seen=[];ran=[]
    def callback(command,description,**kwargs): seen.append(command);return choice
    def fake_run(command,*args,**kwargs): ran.append(command);return {'output':'simulated backend','exit_code':0}
    env=SimpleNamespace(cwd='/tmp',host_cwd=None,execute=fake_run)
    plan=SimpleNamespace(env_type='local',cwd='/tmp',effective_task_id='scratch',config={},effective_timeout=5,auto_background_command=None,promoted_from_foreground_timeout=None,host_cwd=None)
    profile=provider_profile.register()
    try:
      with patch.object(context_session,'docker_argv',named_argv),patch.dict(os.environ,{'HERMES_INTERACTIVE':'1'}),patch.object(provider_services,'synchronous_routes',routed),patch.object(provider_services.shutil,'copytree',staged_copy),patch.object(provider_profile,'load_settings',return_value={'vibe':os.environ['VIBE_TEST_VENV'],'python':os.environ['VIBE_TEST_PYTHON']}),patch('approval.context._get_approval_mode',return_value='manual'),patch('tools.terminal_tool._get_approval_callback',return_value=callback),patch('tools.terminal_tool._plan_execution',return_value=plan),patch('tools.terminal_tool._acquire_env',return_value=env),patch('tools.terminal_tool._call_in_flight',side_effect=lambda *a,**k:contextlib.nullcontext()),patch('tools.terminal_tool._pre_exec_block',return_value=None),patch('tools.terminal_tool.finalize_foreground_result',return_value=json.dumps({'output':'simulated backend','exit_code':0})),patch('tools.schemas.get_tool_definitions',return_value=[{'type':'function','function':TERMINAL_SCHEMA}]),patch('tools.schemas.check_toolset_requirements',return_value={}),patch('hermes_cli.plugins.discover_plugins',return_value=None):
        agent=AIAgent(provider='mistral-vibe-bridge',api_key='synthetic-not-a-real-credential',base_url='https://vibe-bridge.invalid/v1',model='synthetic',quiet_mode=True,skip_context_files=True,skip_memory=True,enabled_toolsets=['terminal'],max_iterations=3)
        result=agent.run_conversation('Perform the synthetic approval test.',system_message='You are a synthetic test assistant.')
      check=subprocess.run(['docker','ps','-a','--filter','name=^/'+container_name+'$','--format','{{.Names}}'],capture_output=True,text=True,timeout=30)
      container_removed=check.returncode==0 and not check.stdout.strip()
      ok=(container_removed and seen==[COMMAND] and ran==([COMMAND] if choice=='once' else []) and Proxy.tools_calls==1 and 'approval test completed' in result.get('final_response','').lower())
      print(json.dumps({'choice':choice,'success':ok,'approval_callbacks':len(seen),'fake_backend_runs':len(ran),'mcp_tool_calls':Proxy.tools_calls,'model_requests':Proxy.stages,'container_removed':container_removed,'final_completed':'approval test completed' in result.get('final_response','').lower()}),flush=True)
      return ok
    finally:
      server.shutdown();server.server_close()

if __name__=='__main__':
    ok=run('deny');ok=run('once') and ok
    raise SystemExit(0 if ok else 1)