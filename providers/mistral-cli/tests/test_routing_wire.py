"""Offline inference captures: real Vibe, disposable bridge copies, synthetic keys."""

import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from mistral_cli import transport
from mistral_cli.profile import Client
from vibe_bridge import provider_services, warm_pool

MODEL = "mistral-5-0-flash"
PROVIDER = (
    '[[providers]]\nname="fixture"\napi_base="http://127.0.0.1:443/v1"\n'
    'api_key_env_var="MISTRAL_API_KEY"\n'
)
ROWS = [
    dict(role="system", content="TEST_IDENTITY"),
    dict(role="user", content="old"),
    dict(role="assistant", content="previous"),
    dict(role="user", content="TEST_CURRENT"),
]
SCHEMA = dict(type="object", properties={"path": dict(type="string")})


class Capture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "tools" in request:  # Exclude auxiliary title generation.
            self.server.requests.put(request)
        base = dict(id="local", object="chat.completion.chunk", created=1, model=MODEL)
        events = [
            dict(
                base,
                choices=[
                    dict(
                        index=0,
                        delta=dict(role="assistant", content="OK"),
                        finish_reason=None,
                    )
                ],
            ),
            dict(base, choices=[dict(index=0, delta={}, finish_reason="stop")]),
            dict(
                base,
                choices=[],
                usage=dict(prompt_tokens=10, completion_tokens=1, total_tokens=11),
            ),
        ]
        if "tools" in request and getattr(self.server, "batches", None):
            batch = self.server.batches.pop(0)
            if batch:
                calls = [
                    dict(
                        index=i,
                        id="abc123x" + str(self.server.requests.qsize()) + str(i),
                        type="function",
                        function=dict(
                            name=name, arguments=json.dumps(dict(path="test.txt"))
                        ),
                    )
                    for i, name in enumerate(batch)
                ]
                events[0]["choices"][0]["delta"] = dict(
                    role="assistant", tool_calls=calls
                )
                events[1]["choices"][0]["finish_reason"] = "tool_calls"
        data = (
            "".join("data: " + json.dumps(e) + "\n\n" for e in events)
            + "data: [DONE]\n\n"
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@unittest.skipUnless(os.getenv("VIBE_DOCKER_TESTS") == "1", "isolated Docker only")
class RoutingWire(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pool = self.root / "pool"
        self.pool.mkdir(mode=0o700)
        self.settings = dict(
            vibe=os.environ["VIBE_TEST_VENV"], python=os.environ["VIBE_TEST_PYTHON"]
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Capture)
        self.server.requests = queue.Queue()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.target = self.server.server_address

    def fixture(self, module, runner, old, new):
        source = Path(module.__file__).parent
        dest = self.root / source.name
        shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__"))
        path = dest / runner
        text = path.read_text()
        self.assertEqual(text.count(old), 1)
        path.write_text(text.replace(old, new))
        return dest

    def setup_cli(self):
        dest = self.fixture(
            transport, "runner.py", 'provider="mistral"', 'provider="fixture"'
        )
        runner = dest / "runner.py"
        runner.write_text(
            runner.read_text().replace(
                " + toml(model))", " + toml(model) + " + repr(PROVIDER) + ")"
            )
        )
        relay = transport.FixedRelay
        self.enterContext(
            patch.object(
                transport, "FixedRelay", lambda path, *_: relay(path, *self.target)
            )
        )
        self.enterContext(
            patch.object(transport, "__file__", str(dest / "transport.py"))
        )

    def test_correction(self):
        from agent.iteration_budget import IterationBudget
        from agent.subagent_lifecycle import bind_subagent_parent
        from types import SimpleNamespace
        from mistral_cli import CLIError

        self.setup_cli()
        native = "read_file"
        direct = "hermes_read_file"

        def invoke(mode):
            owner = SimpleNamespace(
                provider="mistral-cli",
                iteration_budget=IterationBudget(2),
                _api_call_count=1,
                max_iterations=3,
                _interrupt_requested=False,
            )
            before = self.server.requests.qsize()
            self.server.batches = [[native], [direct if mode == "cold" else native]]
            with (
                bind_subagent_parent(owner),
                self.assertLogs(transport.LOG, level="INFO") as logs,
            ):

                def call():
                    return Client("synthetic", self.settings).create(
                        messages=ROWS,
                        model=MODEL,
                        tools=[
                            dict(
                                type="function",
                                function=dict(
                                    name=native, description="read", parameters=SCHEMA
                                ),
                            )
                        ],
                    )

                if mode == "cold":
                    reply = call()
                    self.assertEqual(reply.usage.prompt_tokens, 20)
                    self.assertEqual(
                        [c.function.name for c in reply.choices[0].message.tool_calls],
                        [native],
                    )
                else:
                    with self.assertRaisesRegex(CLIError, "file_system.read_file"):
                        call()
            self.assertIn("CLI pool=" + mode, str(logs.output))
            self.assertEqual(owner.iteration_budget.used, 1)
            self.assertEqual(self.server.requests.qsize() - before, 2)
            messages = self.server.requests.queue[-1]["messages"]
            self.assertIn("hermes_read_file", str(messages[-1]))
            self.assertEqual(sum(m["role"] == "tool" for m in messages), 1)

        self.check_requests("CLI", invoke, correction=True)

    def test_cli(self):
        self.setup_cli()

        def invoke(mode):
            with self.assertLogs(transport.LOG, level="INFO") as logs:
                reply = Client("synthetic", self.settings).create(
                    messages=ROWS,
                    model=MODEL,
                    tools=[
                        dict(
                            type="function",
                            function=dict(
                                name="read_file",
                                description="TEST_READ",
                                parameters=SCHEMA,
                            ),
                        )
                    ],
                )
            self.assertIn("CLI pool=" + mode, str(logs.output))
            self.assertEqual(reply.choices[0].message.content, "OK")

        self.check_requests("CLI", invoke)

    def test_acp(self):
        extra = f'active_model="{MODEL}"\n{PROVIDER}[[models]]\nname="{MODEL}"\nalias="{MODEL}"\nprovider="fixture"\n'
        self.fixture(
            provider_services,
            "container_runner.py",
            "native_names=native_names))",
            "native_names=native_names) + " + repr(extra) + ")",
        )
        routes = provider_services.SandboxRoutes
        self.enterContext(
            patch.object(
                provider_services,
                "SandboxRoutes",
                lambda *a, **kw: routes(
                    *a, **kw, _inference_target_for_test=self.target
                ),
            )
        )

        def invoke(mode):
            tools = [
                dict(name="read_file", description="TEST_READ", inputSchema=SCHEMA)
            ]
            with provider_services.turn_services(
                tools,
                credential_resolver=lambda: "synthetic",
                scratch=tempfile.gettempdir(),
                project=self.root,
                **self.settings,
            ) as services:
                with services.session_factory(ROWS, MODEL) as bound:
                    self.assertEqual(bound.session.timings["pool"], mode)
                    self.assertEqual(
                        bound.session.prompt(bound.sid, "TEST_CURRENT"),
                        ("OK", "end_turn"),
                    )

        self.check_requests("ACP", invoke)

    def check_requests(self, backend, invoke, correction=False):
        prefix = "MISTRAL_" + backend + "_"
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    prefix + "POOL_DIR": str(self.pool),
                    prefix + "POOL_SIZE": "1",
                    prefix + "IDLE_SECONDS": "90",
                },
            )
        )
        invoke("cold")
        (slot,) = self.pool.glob("*/idle-*/id")
        cid = slot.read_text()
        self.addCleanup(warm_pool.retire, slot.parent, cid)
        for _ in range(60):
            try:
                warm_pool.docker("exec", cid, "/usr/bin/test", "-S", "/tmp/claim.sock")
                break
            except subprocess.CalledProcessError:
                time.sleep(1)
        else:
            self.fail("standby not ready")
        with patch.object(warm_pool, "replenish", return_value=None):
            invoke("warm")
        if correction:
            return
        self.assertEqual(self.server.requests.qsize(), 2)
        for mode in ("cold", "warm"):
            with self.subTest(mode=mode):
                req = self.server.requests.get_nowait()
                system = req["messages"][0]["content"]
                self.assertIn("TEST_IDENTITY", system)
                self.assertNotIn("Co-Authored-By: Mistral Vibe", system)
                # Pin the real stock exposure, not the desired execution allowlist.
                expected = {
                    "read_file",
                    "write_file",
                    "edit",
                    "bash",
                    "search_tool_functions",
                    "run_typescript",
                }
                if backend == "CLI":
                    expected.add("hermes_read_file")
                    self.assertIn("Do not use Vibe native tools", system)
                    self.assertIn("hermes_read_file", system)
                else:
                    self.assertIn('"connectors":["mcp_hermes"]', system)
                    self.assertIn("tools.mcp_hermes.hermes_read_file", system)
                self.assertCountEqual(
                    [t["function"]["name"] for t in req["tools"]], expected
                )
