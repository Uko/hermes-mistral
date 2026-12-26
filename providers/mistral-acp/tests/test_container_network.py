import asyncio
import os
from pathlib import Path
import tempfile
import unittest

from vibe_bridge.fixed_relay import FixedRelay

@unittest.skipUnless(os.environ.get('VIBE_DOCKER_TESTS') == '1', 'explicit Docker test only')
class ContainerNetworkTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(os.environ.get('VIBE_DOCKER_LIVE_TLS') == '1', 'explicit live TLS check only')
    async def test_fixed_inference_route_reaches_real_tls_origin(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
            relay = FixedRelay(Path(tmp) / 'inference.sock', 'api.mistral.ai', 443)
            await relay.start()
            try:
                root = Path(__file__).resolve().parent.parent
                p = await asyncio.create_subprocess_exec('docker','run','--rm','--network','none',
                    '--add-host','api.mistral.ai:127.0.0.1','--read-only','--cap-drop','ALL',
                    '--security-opt','no-new-privileges','--user','1000:1000','--pids-limit','64',
                    '--mount',f'type=bind,src={tmp},dst=/proxy,readonly',
                    '--mount',f'type=bind,src={root},dst=/project,readonly',
                    '--env','PYTHONPATH=/project','--entrypoint','python3',
                    'nikolaik/python-nodejs:python3.11-nodejs20','/project/tests/container_tls_probe.py',
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                out, err = await asyncio.wait_for(p.communicate(), 35)
                self.assertEqual(p.returncode, 0, err.decode())
                self.assertIn('verified Mistral TLS handshake: True', out.decode())
            finally:
                await relay.close()

    async def test_two_fixed_routes_and_no_direct_egress(self):
        async def response(payload, reader, writer):
            await reader.read(64); writer.write(payload); await writer.drain()
            writer.close(); await writer.wait_closed()
        servers = []
        relays = []
        with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
            try:
                for name, data in (('inference', b'INFERENCE'), ('mcp', b'MCP')):
                    async def handler(reader, writer, payload=data):
                        await response(payload, reader, writer)
                    server = await asyncio.start_server(handler, '127.0.0.1', 0)
                    servers.append(server)
                    port = server.sockets[0].getsockname()[1]
                    relay = FixedRelay(Path(tmp) / (name + '.sock'), '127.0.0.1', port)
                    await relay.start(); relays.append(relay)
                root = Path(__file__).resolve().parent.parent
                command = ['docker','run','--rm','--network','none','--add-host','api.mistral.ai:127.0.0.1','--read-only',
                    '--cap-drop','ALL','--security-opt','no-new-privileges','--user','1000:1000',
                    '--pids-limit','64','--mount',f'type=bind,src={tmp},dst=/proxy,readonly',
                    '--mount',f'type=bind,src={root},dst=/project,readonly',
                    '--env','PYTHONPATH=/project','--entrypoint','python3',
                    'nikolaik/python-nodejs:python3.11-nodejs20','/project/tests/container_network_probe.py']
                p = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                out, err = await asyncio.wait_for(p.communicate(), 40)
                self.assertEqual(p.returncode, 0, err.decode())
                self.assertIn('direct outbound blocked', out.decode())
            finally:
                for relay in relays: await relay.close()
                for server in servers: server.close(); await server.wait_closed()
