import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mistral_cli import runner, hook, transport, CLIError
from mistral_cli.profile import classify


class Diagnostics(unittest.TestCase):
    def test_direct_hermes_routing(self):
        from mistral_cli.protocol import request

        rows = [dict(role="system", content="IDENTITY"), dict(role="user", content="hi")]
        tools = [dict(type="function", function=dict(name="read_file"))]
        for choice in ("auto", "none"):
            req = request(rows, "m", tools, choice, None)
            self.assertTrue(req["system"].startswith("IDENTITY"))
            self.assertIn("Do not use Vibe native tools", req["system"])
            if choice == "auto":
                self.assertIn("hermes_read_file", req["system"])
                self.assertIn("directly", req["system"])
            else:
                self.assertIn("Do not call any tools", req["system"])
                self.assertNotIn("hermes_read_file", req["system"])

    def test_host_receives_denial(self):
        import asyncio
        from unittest.mock import AsyncMock, Mock
        from mistral_cli.profile import Client

        async def invoke(job, root):
            proc = Mock()
            proc.stdout = asyncio.StreamReader()
            proc.stdin.drain = AsyncMock()
            proc.wait = AsyncMock(return_value=1)
            proc.stdout.feed_data(
                json.dumps(
                    dict(
                        error="Rejected",
                        reason="tool_denied",
                        tool="self.sleep",
                        arguments="PRIVATE",
                    )
                ).encode()
                + b"\n"
            )
            proc.stdout.feed_eof()
            await job.exchange(proc, False, None)

        for stream in (False, True):
            with (
                patch.object(transport.Job, "invoke", invoke),
                self.assertLogs(transport.LOG, level="WARNING") as logs,
                self.assertRaises(CLIError) as caught,
            ):
                response = Client("synthetic", {}).create(
                    messages=[dict(role="user", content="question")],
                    model="m",
                    stream=stream,
                )
                if stream:
                    list(response)
            self.assertEqual(str(logs.output).count("tool_denied connector=cli tool=self.sleep"), 1)
            verdict = classify(caught.exception)
            self.assertIn("self.sleep", verdict["error_context"]["display_message"])
            self.assertNotIn("PRIVATE", str(logs.output))
            self.assertFalse(verdict["retryable"] or verdict["should_fallback"])

    def test_failed_dispatch_and_redaction(self):
        with self.assertRaises(ValueError) as caught:
            runner.validate_dispatch(
                {"status": "failed", "error": "PRIVATE"}, False, [], []
            )
        message = str(transport.runner_error(runner.failure_event(caught.exception)))
        self.assertIn("turn failed", message)
        self.assertNotIn("PRIVATE", message)

    def test_vision(self):
        from mistral_cli.protocol import request

        def build(text, model="mistral-5-0-flash"):
            return request(
                [
                    dict(
                        role="user",
                        content=[
                            dict(type="text", text=text),
                            dict(
                                type="image_url",
                                image_url=dict(url="data:image/png;base64,YWJj"),
                            ),
                        ],
                    )
                ],
                model,
                [],
                None,
                None,
            )

        with self.assertRaises(CLIError):
            build(" /help")
        with self.assertRaises(CLIError):
            build(" $skill")
        with self.assertRaises(CLIError):
            build("look", "unverified")
        req = build("look")
        self.assertEqual(req["prompt"][0], dict(type="text", text="look"))
        self.assertEqual(
            req["prompt"][1]["attachment"]["source"], dict(kind="inline", data="YWJj")
        )

    def test_rejected_turn(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "ROOT", Path(tmp)),
        ):
            root = Path(tmp)
            (root / "request").write_text(json.dumps(dict(names={})))
            sock = SimpleNamespace(failed=False)

            def rejected(reason):
                with self.assertRaises(ValueError) as caught:
                    runner.check_turn(
                        {"id": "a"},
                        {"turn": {"id": "b" if reason == "turn_mismatch" else "a"}},
                        sock,
                    )
                event = runner.failure_event(caught.exception)
                self.assertEqual(event["reason"], reason)
                error = transport.runner_error(event)
                self.assertIsInstance(error, CLIError)
                verdict = classify(error)
                self.assertFalse(verdict["retryable"] or verdict["should_fallback"])
                return verdict["error_context"]["display_message"]

            rejected("missing_pre_llm")
            (root / "pre_llm").touch()
            rejected("turn_mismatch")
            sock.failed = True
            rejected("socket_failed")
            sock.failed = False
            for tool in ("file_system.bash", "invalid PRIVATE data!", "x" * 500):
                self.assertFalse(
                    hook.guard(root, dict(hook_event_name="pre_tool", tool_name=tool))
                )
                message = rejected("tool_denied")
                self.assertIn(
                    tool if tool == "file_system.bash" else "<unidentified>", message
                )
                self.assertNotIn("PRIVATE", message)
                (root / "denied").unlink()
