import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mistral_cli import CLIError
from mistral_cli.hook import guard
from mistral_cli.profile import Client, classify
from mistral_cli.runner import Socket
from mistral_cli.transport import Job


class Boundary(unittest.TestCase):
    def test_discovery(self):
        source = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            shutil.copytree(
                source / "plugin/mistral-cli",
                home / "plugins/model-providers/mistral-cli",
            )
            settings = home / "storage/hermes-vibe-bridge"
            settings.mkdir(parents=True)
            (settings / "settings.toml").write_text('vibe="/vibe"\npython="/python"\n')
            (home / ".env").write_text("MISTRAL_VIBE_API_KEY=test-local-only\n")
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    """
import providers
p = providers.get_provider_profile('mistral-cli')
assert p and p.name == 'mistral-cli' and p.strict_client and p.supports_streaming
assert p.create_client(api_key='stale')._key == 'test-local-only'
assert p.create_agent_client(object())._key == 'test-local-only'
""",
                ],
                env=dict(os.environ, HERMES_HOME=tmp),
                check=True,
            )

    def test_cli_launcher(self):
        from vibe_bridge.launcher import docker_argv

        args = docker_argv(
            project="/p",
            sockets="/s",
            credential="/k",
            vibe="/v",
            python="/py",
            cli_name="mistral-cli-test",
        )
        self.assertEqual(args[-2:], ["-m", "mistral_cli.runner"])
        self.assertIn("--pull=never", args)
        self.assertIn("--read-only", args)
        self.assertEqual(args[args.index("--network") + 1], "none")
        self.assertNotIn("vibe_bridge.container_runner", args)

    def test_length_is_not_success(self):
        client = Client("test", {})

        async def limited(job, root):
            job.events.put(
                dict(
                    answer=dict(content="partial", tool_calls=None),
                    prompt=3,
                    completion=2,
                    cached=0,
                    finish="length",
                )
            )

        with patch.object(Job, "invoke", limited):
            answer = client.create(
                messages=[dict(role="user", content="hi")], model="m"
            )
            self.assertEqual(answer.choices[0].finish_reason, "length")

    def test_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "request").write_text(
                json.dumps(dict(model="m", names={"hermes_lookup": "lookup"}))
            )
            event = dict(hook_event_name="pre_llm", model="m")
            self.assertFalse(guard(root, dict(event, model="other")))
            self.assertTrue(guard(root, event))
            with self.assertRaises(FileExistsError):
                guard(root, event)
            self.assertFalse(
                guard(root, dict(hook_event_name="pre_tool", tool_name="bash"))
            )

    def test_dispatch(self):
        from mistral_cli.runner import validate_dispatch

        turn = dict(status="completed", stopReason="limit")

        def pair(cid):
            return (
                dict(id=cid, function=dict(name="lookup", arguments='{"n": 1}')),
                dict(toolCallId=cid, name="hermes.hermes_lookup", input={"n": 1}),
            )

        a, x = pair("a")
        b, y = pair("b")
        validate_dispatch(turn, True, [a, b], [y, x])
        for invalid in (
            [x],
            [x, x],
            [x, y, x],
            [x, dict(y, input={"n": 2})],
            [x, dict(y, name="hermes.hermes_write")],
            [x, dict(y, toolCallId="c")],
        ):
            with self.assertRaises(ValueError):
                validate_dispatch(turn, True, [a, b], invalid)
        for invalid in (
            dict(turn, status="failed"),
            dict(turn, error={"code": "fault"}),
            dict(turn, stopReason="length"),
            dict(turn, budgetStopReason="token_limit"),
        ):
            with self.assertRaises(ValueError):
                validate_dispatch(invalid, True, [a], [x])
        with self.assertRaises(ValueError):
            validate_dispatch(turn, False, [a], [x])

    def test_socket_never_executes(self):
        async def probe():
            sock = Socket(dict(names={"hermes_lookup": "lookup"}, tools=[]))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "s"
                async with await asyncio.start_unix_server(sock.serve, path):

                    async def call(method, **params):
                        r, w = await asyncio.open_unix_connection(path)
                        w.write(
                            json.dumps(
                                dict(id=1, method=method, params=params)
                            ).encode()
                            + b"\n"
                        )
                        data = json.loads(await r.readline())
                        w.close()
                        await w.wait_closed()
                        return data

                    await call(
                        "agent/initialize", protocolVersion=2, vibeVersion="3.2.9"
                    )
                    reply = await call(
                        "tools/call",
                        name="hermes.hermes_lookup",
                        toolCallId="abc",
                        input={},
                    )
                    self.assertEqual(reply["error"]["code"], -32002)
                    self.assertFalse(sock.failed)
                    await call("sandbox/execute", command="false")
                    self.assertTrue(sock.failed)

        asyncio.run(probe())

    def test_cancel_stream_no_replay(self):
        client = Client("test", {})
        runs = []

        async def waiting(job, root):
            runs.append(job.name)
            job.events.put(dict(delta=dict(content="partial")))
            await asyncio.to_thread(job.cancelled.wait, 3)

        with patch.object(Job, "invoke", waiting):
            it = client.create(
                messages=[dict(role="user", content="hi")], model="m", stream=True
            )
            self.assertEqual(next(it).choices[0].delta.content, "partial")
            client.cancel()
            with self.assertRaises(CLIError) as caught:
                next(it)
            self.assertFalse(classify(caught.exception)["retryable"])
            self.assertEqual(len(runs), 1)
            self.assertFalse(client._active)
