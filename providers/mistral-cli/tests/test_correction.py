import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import json
from mistral_cli import runner, transport, hook


class Correction(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.req = dict(names={"hermes_read_file": "read_file"}, model="m")
        (self.root / "request").write_text(json.dumps(self.req))
        self.item = dict(
            tool_name="file_system.read_file",
            tool_call_id="abc",
            tool_input={"path": "private"},
        )
        self.done = dict(id="t", status="completed", stopReason="limit")
        self.sock = NS(calls=[], failed=False, ready=True)
        self.session = runner.Session(None)
        self.session.done = self.done
        self.assertTrue(
            hook.guard(self.root, dict(hook_event_name="pre_llm", model="m"))
        )
        self.assertFalse(
            hook.guard(self.root, dict(hook_event_name="pre_tool", **self.item))
        )

    def target(self, *calls):
        return runner.correction_target(
            self.root, self.req, self.session, self.sock, dict(tool_calls=list(calls))
        )

    def test_exact_receipt(self):
        self.assertEqual(self.target(self.item), "hermes_read_file")
        for k, v in [
            ("tool_call_id", "other"),
            ("tool_name", "unknown"),
            ("tool_input", None),
        ]:
            self.assertIsNone(self.target(dict(self.item, **{k: v})))
        self.assertIsNone(self.target(self.item, self.item))
        for obj, name, value in [
            (self.session, "aborted", True),
            (self.session, "text", "x"),
            (self.sock, "calls", [{}]),
            (self.sock, "failed", True),
        ]:
            old = getattr(obj, name)
            setattr(obj, name, value)
            self.assertIsNone(self.target(self.item))
            setattr(obj, name, old)
        for key in ["budgetStopReason", "error", "stopReason", "status"]:
            old = self.done.get(key)
            self.done[key] = "bad"
            self.assertIsNone(self.target(self.item))
            self.done[key] = old
        self.req["names"].clear()
        self.assertIsNone(self.target(self.item))

    def test_double_denial(self):
        hook.guard(self.root, dict(hook_event_name="pre_tool", **self.item))
        self.assertIsNone(self.target(self.item))

    def test_budget(self):
        from agent.iteration_budget import IterationBudget
        from agent.subagent_lifecycle import bind_subagent_parent

        a = NS(
            provider="mistral-cli",
            iteration_budget=IterationBudget(1),
            _api_call_count=1,
            max_iterations=2,
            _interrupt_requested=False,
        )
        self.assertFalse(transport.Job(None, self.req).authorize())
        with bind_subagent_parent(a):
            j = transport.Job(None, self.req)
            j.cancel()
            self.assertFalse(j.authorize())
            a._interrupt_requested = True
            self.assertFalse(transport.Job(None, self.req).authorize())
            a._interrupt_requested = False
            stale = transport.Job(None, self.req)
            a.iteration_budget = IterationBudget(1)
            self.assertFalse(stale.authorize())
            self.assertTrue(transport.Job(None, self.req).authorize())
            self.assertFalse(transport.Job(None, self.req).authorize())
