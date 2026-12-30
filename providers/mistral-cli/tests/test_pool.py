import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from contextlib import contextmanager

from mistral_cli.profile import Client
from mistral_cli.transport import Job
from vibe_bridge.warm_pool import CLI


class Pool(unittest.TestCase):
    def test_handoff_failure_no_retry(self):
        modes = []

        @contextmanager
        def claim(backend, **kwargs):
            self.assertEqual(backend, CLI)
            self.assertEqual(
                set(p.name for p in kwargs["sockets"].iterdir()), {"inference.sock"}
            )
            try:
                yield ["attach"], {"pool": "warm", "checkout_ms": 5}, None
            finally:
                modes.append("retire")

        async def failed(*args, **kwargs):
            modes.append(args)
            raise OSError

        job = Job(Client("test-only", {"vibe": "/vibe", "python": "/python"}), {})
        with (
            tempfile.TemporaryDirectory() as root,
            patch("mistral_cli.transport.reserve", claim),
            patch("asyncio.create_subprocess_exec", failed),
            self.assertRaises(OSError),
        ):
            asyncio.run(job.invoke(Path(root)))
        self.assertEqual(modes, [("attach",), "retire"])

    def test_credential_and_refill(self):
        async def probe(warm):
            job = Job(Client("test-only", {}), {"prompt": "test"})
            job.started = 0
            proc = Mock()
            from unittest.mock import AsyncMock

            proc.stdin.drain = AsyncMock()
            proc.stdout.readline = AsyncMock(
                side_effect=[b'{"ready":true}\n', b'{"answer":{}}\n', b""]
            )
            proc.wait = AsyncMock(return_value=0)
            refill = Mock()
            await job.exchange(proc, warm, refill)
            data = json.loads(proc.stdin.write.call_args.args[0])
            self.assertEqual("credential" in data, warm)
            self.assertNotIn("credential", job.req)
            refill.assert_called_once_with()

        for warm in [False, True]:
            asyncio.run(probe(warm))
