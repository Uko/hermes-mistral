"""Exercise the stock app server through the isolated CLI transport; no paid inference."""

import json
import os
import queue
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from mistral_cli import transport
from mistral_cli.profile import Client


def content(text):
    import base64
    import struct
    import zlib

    pixel = b"\xff\x00\x00" if text == "OLD_USER" else b"\x00\x00\xff"

    def chunk(kind, data):
        return (
            struct.pack("!I", len(data))
            + kind
            + data
            + struct.pack("!I", zlib.crc32(kind + data))
        )

    data = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack("!2I5B", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\0" + pixel))
        + chunk(b"IEND", b"")
    )
    return [
        {"type": "text", "text": text},
        {
            "type": "image_url",
            "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(data).decode()
            },
        },
    ]


@unittest.skipUnless(os.getenv("VIBE_DOCKER_TESTS") == "1", "isolated Docker only")
class ImageWire(unittest.TestCase):
    def test_cli_image_payload(self):
        captured = queue.Queue()

        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                captured.put(
                    json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                )
                common = {
                    "id": "synthetic",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "synthetic",
                }
                events = [
                    {
                        **common,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": "OK"},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        **common,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    },
                    {
                        **common,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 1,
                            "total_tokens": 11,
                        },
                    },
                ]
                payload = (
                    "".join("data: " + json.dumps(event) + "\n\n" for event in events)
                    + "data: [DONE]\n\n"
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        launch = transport.Job.cold_args

        def local(job, root, sockets, sources):
            args = launch(job, root, sockets, sources)
            # Only the disposable bridge copy gets a local provider. No stock client edits.
            runner = root / "code/mistral_cli/runner.py"
            config = '[[providers]]\nname="fixture"\napi_base="http://127.0.0.1:443/v1"\napi_key_env_var="MISTRAL_API_KEY"\n'
            runner.chmod(0o600)
            runner.write_text(
                runner.read_text()
                .replace('provider="mistral"', 'provider="fixture"')
                .replace(" + toml(model))", " + toml(model) + " + repr(config) + ")")
            )
            return args

        rows = [
            dict(role="system", content="SYSTEM_IDENTITY"),
            dict(role="user", content=content("OLD_USER")),
            dict(role="assistant", content="OLD_ASSISTANT"),
            dict(role="user", content=content("CURRENT_USER")),
        ]
        client = Client(
            "synthetic",
            dict(
                vibe=os.environ["VIBE_TEST_VENV"], python=os.environ["VIBE_TEST_PYTHON"]
            ),
        )
        relay = transport.FixedRelay
        with (
            patch.dict(os.environ, MISTRAL_CLI_POOL_DIR=""),
            patch.object(transport.Job, "cold_args", local),
            patch.object(
                transport,
                "FixedRelay",
                lambda path, *_: relay(path, "127.0.0.1", server.server_port),
            ),
        ):
            response = client.create(messages=rows, model="mistral-5-0-flash")

            # Exercise Hermes's vision resolver and actual awaited completion, not
            # just the synchronous provider or image serialization.
            import asyncio
            from mistral_cli import register
            from tools.vision_tools import _call_vision_llm

            profile = register()
            with (
                patch.object(
                    type(profile),
                    "resolve_api_key_secret",
                    return_value=("synthetic", "test"),
                ),
                patch(
                    "mistral_cli.profile.load_settings", return_value=client.settings
                ),
            ):
                analysis = asyncio.run(
                    _call_vision_llm(
                        dict(
                            task="vision",
                            provider="mistral-cli",
                            model="mistral-5-0-flash",
                            messages=[rows[-1]],
                            timeout=100,
                        ),
                        "empty",
                    )
                )
                self.assertEqual(analysis, "OK")
        self.assertEqual(response.choices[0].message.content, "OK")
        users = [m for m in captured.get(timeout=2)["messages"] if m["role"] == "user"]
        vision = captured.get(timeout=2)
        self.assertIn(
            content("CURRENT_USER")[1]["image_url"]["url"], repr(vision["messages"])
        )
        self.assertTrue(captured.empty())
        self.assertEqual(len(users), 2)
        for user, marker in zip(users, ("OLD_USER", "CURRENT_USER")):
            self.assertIn(marker, repr(user))
            self.assertIn(content(marker)[1]["image_url"]["url"], repr(user))
