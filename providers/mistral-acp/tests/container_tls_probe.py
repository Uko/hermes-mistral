"""TLS handshake only: no credentials, HTTP request or inference."""
import asyncio
import ssl
from pathlib import Path
from vibe_bridge.fixed_relay import LocalRelay

async def main():
    relay = LocalRelay(Path('/proxy/inference.sock'), port=443)
    await relay.start()
    try:
        context = ssl.create_default_context()
        reader, writer = await asyncio.wait_for(asyncio.open_connection(
            'api.mistral.ai', 443, ssl=context, server_hostname='api.mistral.ai'), 20)
        print('verified Mistral TLS handshake:', bool(writer.get_extra_info('ssl_object')))
        writer.close(); await writer.wait_closed()
    finally:
        await relay.close()
asyncio.run(main())
