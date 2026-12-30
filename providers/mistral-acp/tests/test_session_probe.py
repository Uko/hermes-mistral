"""Experimental no-inference ACP session probe with a synthetic key."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
import secrets
from vibe_bridge.launcher import docker_argv
from vibe_bridge.sandbox import SandboxRoutes
from vibe_bridge.broker import Bridge
from vibe_bridge.mcp_bridge import MCPBridge

@unittest.skipUnless(os.environ.get('VIBE_DOCKER_TESTS') == '1', 'explicit Docker test only')
class SessionProbe(unittest.IsolatedAsyncioTestCase):
    async def test_acp_session_opens_with_injected_mcp(self):
        broker = Bridge(['clock'])
        server = MCPBridge(broker, [{'name':'clock', 'description':'Return a synthetic time',
            'inputSchema':{'type':'object','properties':{}}}], token='synthetic-test-token')
        server.start()
        self.addCleanup(server.close)
        self.addCleanup(broker.close)
        with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
            fake = Path(tmp)/'credential'
            fake.write_text('synthetic-not-a-real-credential'); fake.chmod(0o600)
            prompt = Path(tmp)/'system-prompt'
            prompt.write_text('Synthetic Hermes identity for testing.'); prompt.chmod(0o600)
            history=Path(tmp)/'history'
            history.write_text(json.dumps([{'role':'user','content':'SYNTHETIC_PREVIOUS_USER'},{'role':'assistant','content':None,'tool_calls':[{'id':'synthetic-call','type':'function','function':{'name':'clock','arguments':'{}'}}]},{'role':'tool','tool_call_id':'synthetic-call','content':'SYNTHETIC_TOOL_RESULT'},{'role':'assistant','content':'SYNTHETIC_PREVIOUS_ASSISTANT'}])); history.chmod(0o600)
            async with SandboxRoutes(tmp, mcp_port=server.port) as routes:
                cmd = docker_argv(project=str(Path(__file__).resolve().parent.parent),
                    vibe=os.environ['VIBE_TEST_VENV'],
                    python=os.environ['VIBE_TEST_PYTHON'],
                    sockets=str(routes.directory), credential=str(fake), tools=['clock'], system_prompt_file=str(prompt), history_file=str(history))
                name = 'hermes-vibe-test-' + secrets.token_hex(4)
                cmd[2:2] = ['--name', name]
                p = await asyncio.create_subprocess_exec(*cmd, stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
                updates=[]; imported_sessions=[]
                async def request(id, method, params):
                    p.stdin.write((json.dumps({'jsonrpc':'2.0','id':id,'method':method,'params':params})+'\n').encode()); await p.stdin.drain()
                    async with asyncio.timeout(30):
                        while line := await p.stdout.readline():
                            reply = json.loads(line)
                            if reply.get('method') == 'session/update': updates.append(reply)
                            if reply.get('method') == 'hermes/context_imported': imported_sessions.append(reply['params']['sessionId'])
                            if reply.get('id') == id and ('result' in reply or 'error' in reply): return reply
                    self.fail('no response')
                try:
                    reply = await request(1,'initialize',{'protocolVersion':1,'clientCapabilities':{},'clientInfo':{'name':'test','version':'0.1'}})
                    self.assertIn('result', reply)
                    reply = await request(2,'session/new',{'cwd':'/tmp/work','mcpServers':[{'type':'http','name':'hermes','url':'http://127.0.0.1:17845/mcp','headers':[{'name':'Authorization','value':'Bearer synthetic-test-token'}]}]})
                    self.assertIn('result', reply, 'session did not open: '+str(reply.get('error',{}).get('code')))
                    sid = reply['result']['sessionId']
                    selected = await request(4,'session/set_config_option',{'sessionId':sid,'configId':'agent','value':'hermes'})
                    self.assertNotIn('error',selected)
                    self.assertTrue(any(o.get('id') == 'agent' and o.get('currentValue') == 'hermes' for o in selected['result'].get('configOptions',[])))
                    script = "import socket; s=socket.socket(); s.settimeout(2); raise SystemExit(0 if s.connect_ex(('1.1.1.1',443)) != 0 else 1)"
                    probe = await asyncio.create_subprocess_exec('docker','exec',name,'/python/bin/python3.14','-c',script,
                            stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.DEVNULL)
                    self.assertEqual(await asyncio.wait_for(probe.wait(), 8), 0, 'running sandbox allowed direct outbound')
                    script2 = "import tomllib; from vibe.core.config.harness_files import init_harness_files_manager; from vibe.core.config.vibe_schema import VibeConfigSchema; from vibe.core.tools.manager import ToolManager; init_harness_files_manager('user','project'); c=VibeConfigSchema.model_validate(tomllib.load(open('/tmp/vibe/config.toml','rb'))); assert c.enabled_tools==['hermes_clock']; assert not c.enable_subagents and not c.enable_background_processes; assert not ToolManager(lambda:c,defer_mcp=True).available_tools"
                    policy_probe = await asyncio.create_subprocess_exec('docker','exec',name,'/python/bin/python3.14','-c',script2,
                            stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.DEVNULL)
                    self.assertEqual(await asyncio.wait_for(policy_probe.wait(), 12), 0, 'native catalogue not empty under launcher config')
                    script3 = "from pathlib import Path; from vibe.core.config.harness_files import init_harness_files_manager; from vibe.core.agents.models import AgentProfile; from vibe.app_server._runtime import _agent_profile_prompt; init_harness_files_manager('user','project'); profile=AgentProfile.from_toml(Path('/tmp/vibe/agents/hermes.toml')); text,error=_agent_profile_prompt(profile); assert not error; assert text==Path('/tmp/vibe/prompts/hermes.md').read_text().strip(); assert text.splitlines()[0]=='Synthetic Hermes identity for testing.'; assert 'tools.mcp_hermes.clock' in text"
                    context_probe=await asyncio.create_subprocess_exec('docker','exec',name,'/python/bin/python3.14','-c',script3,stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.DEVNULL)
                    self.assertEqual(await asyncio.wait_for(context_probe.wait(),30),0,'native system prompt was not loaded')
                    self.assertEqual(len(imported_sessions),1,'runner did not import exactly one session')
                    imported_sid=imported_sessions[0]
                    updates.clear()
                    loaded=await request(5,'session/load',{'sessionId':imported_sid,'cwd':'/tmp/work','mcpServers':[{'type':'http','name':'hermes','url':'http://127.0.0.1:17845/mcp','headers':[{'name':'Authorization','value':'Bearer synthetic-test-token'}]}]})
                    self.assertNotIn('error',loaded)
                    print('synthetic model config:',[o for o in loaded.get('result',{}).get('configOptions',[]) if o.get('id')=='model'])
                    self.assertIn('SYNTHETIC_PREVIOUS_USER',repr(updates))
                    self.assertIn('SYNTHETIC_PREVIOUS_ASSISTANT',repr(updates))
                    selected=await request(6,'session/set_config_option',{'sessionId':imported_sid,'configId':'agent','value':'hermes'})
                    self.assertNotIn('error',selected)
                    self.assertTrue(any(o.get('id')=='agent' and o.get('currentValue')=='hermes' for o in selected['result'].get('configOptions',[])))
                    reply = await request(3,'session/prompt',{'sessionId':imported_sid,'prompt':[{'type':'text','text':'Use the clock tool.'}]})
                    print('synthetic prompt outcome:', 'error' if 'error' in reply else reply.get('result',{}).get('stopReason','unknown'))
                    self.assertGreater(server.method_count('tools/list'), 0, 'Vibe did not discover the bridge')
                finally:
                    p.stdin.close()
                    try:
                        await asyncio.wait_for(p.wait(), 20)
                    except asyncio.TimeoutError:
                        stopper = await asyncio.create_subprocess_exec('docker','stop','--time','2',name,
                            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
                        await stopper.wait()
                        await asyncio.wait_for(p.wait(), 8)
                    check = await asyncio.create_subprocess_exec('docker','inspect',name,
                        stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.DEVNULL)
                    self.assertNotEqual(await check.wait(), 0, 'test container still present')
        # addCleanup handles broker and HTTP server shutdown.