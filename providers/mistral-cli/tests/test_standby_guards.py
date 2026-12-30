import asyncio
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import AsyncMock, patch, Mock

from mistral_cli import runner
from vibe_bridge.launcher import sandbox_args, IMAGE


class StandbyGuards(unittest.TestCase):
    def test_model_mismatch_before_ready(self):
        session = runner.Session(None)
        config = dict(active_model="other", models={"requested": {"thinking": "low"}})
        session.rpc = AsyncMock(
            side_effect=[
                {"serverInfo": {"version": runner.VERSION}},
                None,
                {"state": {"session": {"id": "s"}}},
                {},
                {"config": config},
                AssertionError("turn started"),
            ]
        )
        with patch.object(runner, "emit") as emit, self.assertRaises(ValueError):
            asyncio.run(
                session.drive(
                    dict(model="requested", thinking="low", prompt="hi"),
                    Mock(ready=True, failed=False),
                    None,
                    {},
                )
            )
        emit.assert_not_called()

    def test_credential_parity(self):
        for warm in (False, True):
            for raw in ("  test-only\n", " \t\n"):
                frame = {"credential": raw} if warm else {}
                with patch.object(Path, "read_text", return_value=raw) as read:
                    if raw.strip():
                        self.assertEqual(
                            runner.take_credential(frame, warm), "test-only"
                        )
                    else:
                        with self.assertRaises(ValueError):
                            runner.take_credential(frame, warm)
                    self.assertEqual(read.called, not warm)
                    self.assertNotIn("credential", frame)

    @unittest.skipUnless(os.getenv("VIBE_DOCKER_TESTS") == "1", "isolated Docker only")
    def test_pid1_stalled_preload(self):
        # Exercise real runner initialization, shortening only the alarm and
        # substituting a bounded stall for the first child launch. No key or network.
        providers = Path(__file__).resolve().parents[2]
        for module, entry in [
            ("vibe_bridge.container_runner", "run"),
            ("mistral_cli.runner", "main"),
        ]:
            with self.subTest(module=module):
                probe = f"""
import asyncio, signal, os, sys
import {module} as target
assert os.getpid() == 1
sys.argv = ['test', 'standby', '30']
arm = signal.alarm
signal.alarm = lambda seconds: arm(1 if seconds else 0)
async def stall(*args, **kwargs):
    print('stalled', flush=True)
    await asyncio.sleep(3)
    raise SystemExit(42)
asyncio.create_subprocess_exec = stall
asyncio.run(target.{entry}())
"""
                args = sandbox_args() + ["--pull=never"]
                for src, dst in [
                    (providers / "mistral-cli/mistral_cli", "/project/mistral_cli"),
                    (providers / "mistral-acp/vibe_bridge", "/project/vibe_bridge"),
                    (os.environ["VIBE_TEST_VENV"], "/vibe"),
                    (os.environ["VIBE_TEST_PYTHON"], "/python"),
                ]:
                    args.extend(["--mount", f"type=bind,src={src},dst={dst},readonly"])
                args.extend(
                    [
                        "--env",
                        "PYTHONPATH=/project:/vibe/lib/python3.14/site-packages",
                        "--entrypoint",
                        "/python/bin/python3.14",
                        IMAGE,
                        "-c",
                        probe,
                    ]
                )
                result = subprocess.run(args, capture_output=True, timeout=45)
                self.assertEqual(result.stdout.strip(), b"stalled", result.stderr)
                self.assertEqual(result.returncode, 124)
