import asyncio
import tempfile
import unittest
from vibe_bridge.sandbox import SandboxRoutes

class SandboxRoutesTests(unittest.IsolatedAsyncioTestCase):
    async def test_fixed_two_socket_routes_and_cleanup(self):
        async def handler(reader, writer):
            writer.write(await reader.read(64)); await writer.drain()
            writer.close(); await writer.wait_closed()
        server = await asyncio.start_server(handler, '127.0.0.1', 0)
        port = server.sockets[0].getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp:
            async with SandboxRoutes(tmp, mcp_port=port, _inference_target_for_test=('127.0.0.1',port)) as routes:
                for filename in ('inference.sock','mcp.sock'):
                    reader, writer = await asyncio.open_unix_connection(str(routes.directory / filename))
                    writer.write(filename.encode()); await writer.drain()
                    self.assertEqual(await reader.read(64), filename.encode())
                    writer.close(); await writer.wait_closed()
                directory = routes.directory
            self.assertFalse(directory.exists())
        server.close(); await server.wait_closed()

    async def test_invalid_mcp_port_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                SandboxRoutes(tmp, mcp_port=0)
