"""Container bootstrap integration; fake key, no inference."""
import asyncio
import os
from pathlib import Path
import tempfile
import unittest
from vibe_bridge.broker import Bridge
from vibe_bridge.context_session import container_session_factory
from vibe_bridge.launcher import docker_argv
from vibe_bridge.mcp_bridge import MCPBridge
from vibe_bridge.sandbox import SandboxRoutes

@unittest.skipUnless(os.environ.get('VIBE_DOCKER_TESTS')=='1','explicit Docker test only')
class ContextSessionDocker(unittest.IsolatedAsyncioTestCase):
    async def test_context_session_uses_real_runner_and_vibe(self):
        broker=Bridge(['clock']); self.addCleanup(broker.close)
        mcp=MCPBridge(broker,[{'name':'clock','description':'synthetic','inputSchema':{'type':'object','properties':{}}}],token='synthetic-token')
        mcp.start(); self.addCleanup(mcp.close)
        with tempfile.TemporaryDirectory() as tmp:
            credential=Path(tmp)/'credential'; credential.write_text('synthetic-not-a-real-credential'); credential.chmod(0o600)
            async with SandboxRoutes(tmp,mcp_port=mcp.port) as routes:
                rows=[{'role':'system','content':'Synthetic identity.'},{'role':'user','content':'Old question.'},{'role':'assistant','content':'Old answer.'},{'role':'user','content':'Current question.'}]
                def run():
                    servers=[{'type':'http','name':'hermes','url':'http://127.0.0.1:17845/mcp','headers':[{'name':'Authorization','value':'Bearer synthetic-token'}]}]
                    factory=container_session_factory(project=str(Path(__file__).resolve().parent.parent),vibe=os.environ['VIBE_TEST_VENV'],python=os.environ['VIBE_TEST_PYTHON'],sockets=str(routes.directory),credential=str(credential),tools=['clock'],mcp_servers=servers)
                    with factory(rows,'mistral-large-4-0') as bound:
                        self.assertTrue(bound.guard(bound.session,bound.sid,rows))
                await asyncio.wait_for(asyncio.to_thread(run),100)