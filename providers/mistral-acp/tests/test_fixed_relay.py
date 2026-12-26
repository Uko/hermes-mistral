import asyncio
import os
import tempfile
import unittest
from pathlib import Path

from vibe_bridge.fixed_relay import FixedRelay, LocalRelay


class FixedRelayTests(unittest.IsolatedAsyncioTestCase):
    async def test_refuses_existing_socket_path(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
            path = Path(tmp) / 'occupied'
            path.write_text('do not replace')
            relay = FixedRelay(path, '127.0.0.1', 1)
            with self.assertRaises(FileExistsError):
                await relay.start()
            self.assertEqual(path.read_text(), 'do not replace')

    async def test_refuses_non_private_socket_directory(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
            os.chmod(tmp, 0o755)
            relay = FixedRelay(Path(tmp) / 'relay.sock', '127.0.0.1', 1)
            with self.assertRaises(PermissionError):
                await relay.start()

    async def test_loopback_relay_reaches_fixed_unix_socket(self):
        async def echo(reader, writer):
            writer.write(await reader.read(1024)); await writer.drain()
            writer.close(); await writer.wait_closed()
        with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
            path = Path(tmp) / 'target.sock'
            server = await asyncio.start_unix_server(echo, path=str(path))
            relay = LocalRelay(path, port=0)
            await relay.start()
            reader, writer = await asyncio.open_connection('127.0.0.1', relay.port)
            writer.write(b'hello'); await writer.drain()
            self.assertEqual(await asyncio.wait_for(reader.read(1024), 2), b'hello')
            writer.close(); await writer.wait_closed()
            await relay.close()
            server.close(); await server.wait_closed()

    async def test_unix_client_reaches_only_preselected_tcp_service(self):
        received = []
        async def echo(reader, writer):
            data = await reader.read(1024)
            received.append(data)
            writer.write(b'fixed:' + data)
            await writer.drain()
            writer.close()
            await writer.wait_closed()
        server = await asyncio.start_server(echo, '127.0.0.1', 0)
        port = server.sockets[0].getsockname()[1]
        with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
            relay = FixedRelay(Path(tmp) / 'relay.sock', '127.0.0.1', port)
            await relay.start()
            reader, writer = await asyncio.open_unix_connection(str(relay.path))
            writer.write(b'CONNECT other.example:443'); await writer.drain()
            self.assertEqual(await asyncio.wait_for(reader.read(1024), 2), b'fixed:CONNECT other.example:443')
            self.assertEqual(received, [b'CONNECT other.example:443'])
            writer.close(); await writer.wait_closed()
            await relay.close()
        server.close(); await server.wait_closed()
