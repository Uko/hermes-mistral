"""Child of the synthetic network-disabled Docker integration test."""
import asyncio
import socket
from pathlib import Path
from vibe_bridge.fixed_relay import LocalRelay

async def main():
    inference = LocalRelay(Path('/proxy/inference.sock'), port=443)
    mcp = LocalRelay(Path('/proxy/mcp.sock'), port=0)
    await inference.start(); await mcp.start()
    try:
        for host, relay, expected in (('api.mistral.ai', inference, b'INFERENCE'), ('127.0.0.1', mcp, b'MCP')):
            reader, writer = await asyncio.open_connection(host, relay.port)
            writer.write(b'probe'); await writer.drain()
            actual = await asyncio.wait_for(reader.read(64), 5)
            writer.close(); await writer.wait_closed()
            assert actual == expected, (actual, expected)
        with socket.socket() as s:
            s.settimeout(2)
            assert s.connect_ex(('1.1.1.1', 443)) != 0
        print('synthetic inference + mcp routes passed; direct outbound blocked')
    finally:
        await inference.close(); await mcp.close()

asyncio.run(main())
