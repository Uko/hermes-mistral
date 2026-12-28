import contextlib
import io
import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import recovery_checks as rc


class RecoveryChecks(unittest.TestCase):
    def test_free_and_explicit(self):
        with (
            patch.object(rc.live, "connect", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(rc.main([]), 0)
            for args in [
                ["--bill"],
                ["--billable"],
                ["--route", "mistral-api", "--case", "controlled"],
            ]:
                with self.assertRaises(SystemExit):
                    rc.main(args)

    def test_only_visible_answer_counts(self):
        hidden = {"type": "thinking", "text": "abc123"}
        self.assertEqual(rc.classify([hidden], "abc123"), "empty")
        self.assertEqual(
            rc.classify([hidden, {"type": "text", "text": "abc123"}], "abc123"), "exact"
        )

    def test_scoring(self):
        for text, outcome in [
            (None, "empty"),
            ("wrong", "incorrect"),
            ("abc1234", "incorrect"),
            ("abc123", "exact"),
            ("ID: abc123", "with_text"),
        ]:
            self.assertEqual(rc.classify(text, "abc123"), outcome)
        self.assertEqual(rc.verdict([dict(hit=False, good=True)]), "NOT_EXERCISED")
        lost = dict(hit=True, good=False, raw="with_text", returned="absent")
        self.assertEqual(rc.verdict([lost]), "DROPPED_ANSWER")
        self.assertEqual(rc.verdict([lost, dict(good=True)]), "RECOVERED_RETRY")
        self.assertEqual(rc.verdict([lost, dict(good=False)]), "RETRY_FAILED")

    def test_api_recovery(self):
        for case in ["terminal", "skill"]:
            rows, tool = rc.fixture("mistral-api", case)

            def create(**kw):
                self.assertEqual(kw["model"], "test-id")
                replies = [
                    json.loads(x["content"])
                    for x in kw["messages"]
                    if x["role"] == "tool"
                ]
                if len(replies) == 2:
                    self.assertIn("error", replies[0])
                    self.assertEqual(replies[1]["code"], "abc123")
                    msg = NS(content="Code: abc123", tool_calls=None)
                else:
                    name, args = rc.LOOKUPS[case]
                    msg = NS(
                        content=None,
                        tool_calls=[
                            NS(
                                id="call" + str(len(replies)),
                                function=NS(name=name, arguments=json.dumps(args)),
                            )
                        ],
                    )
                return NS(
                    choices=[
                        NS(
                            message=msg,
                            finish_reason="tool_calls" if msg.tool_calls else "stop",
                        )
                    ]
                )

            client = NS(chat=NS(completions=NS(create=create)))
            with patch.object(
                rc.live, "connect", return_value=contextlib.nullcontext(client)
            ) as connect:
                result = rc.exercise("mistral-api", case, "test-id", "abc123")
            connect.assert_called_once_with("mistral-api")
            self.assertEqual(rc.verdict(result), "PASS")
            self.assertNotIn("abc123", json.dumps(result))

    def test_controlled_isolated_and_not_reinjected(self):
        rc.live.profiles()
        from vibe_bridge import context_session

        original = context_session.ACPSession

        def request(self, method, params, **kw):
            return {"stopReason": "end_turn"}

        with patch.object(original, "request", request):
            for inject in [True, False]:
                report = dict(hit=False, states=[])
                with rc.observe("controlled", report, "abc123", inject):
                    cls = context_session.ACPSession
                    session = cls.__new__(cls)
                    session._turn_tools = {"s": {}}
                    session._turn_text = {"s": ["ID: abc123"]}
                    if hasattr(session, "_describe_update"):
                        session._tool_details = {"s": {}}
                    session._native_names = set()
                    session.request("session/prompt", {"sessionId": "s"})
                    self.assertEqual(report["raw"], "with_text")
                    self.assertEqual(report["hit"], inject)
                    self.assertEqual(len(report["states"]), 3 if inject else 0)
                self.assertIs(context_session.ACPSession, original)

    def test_retry_preserves_result_and_does_not_repeat_tool(self):
        rc.live.profiles()
        from vibe_bridge.completion_driver import DriverError

        rows_seen = []

        def drive(client, model, rows, tool, code, report, api):
            rows_seen.append(len(rows))
            if len(rows) == 2:
                report.update(hit=True, injected=3, loaded=True, raw="exact")
                rows.append(dict(role="tool", content="fixture"))
                raise DriverError("fixture")
            self.assertTrue(report["loaded"])
            report.update(good=True, returned="exact")

        for retry in (False, True):
            rows_seen.clear()
            with (
                patch.object(rc, "drive", drive),
                patch.object(
                    rc.live,
                    "connect",
                    side_effect=lambda route: contextlib.nullcontext(),
                ),
                patch(
                    "agent.error_classifier.classify_api_error",
                    return_value=NS(retryable=retry, should_fallback=False),
                ),
            ):
                turns = rc.exercise(rc.ACP, "controlled", "test", "abc123")
            self.assertEqual(rows_seen, [2, 3] if retry else [2])
            self.assertEqual(
                rc.verdict(turns), "RECOVERED_RETRY" if retry else "DROPPED_ANSWER"
            )

    def test_no_false_pass(self):
        self.assertEqual(
            rc.verdict([dict(hit=False, good=False, error="ValueError")]), "ERROR"
        )
        self.assertEqual(
            rc.verdict([dict(hit=True, good=True, after_failure=False)]),
            "ORDER_MISMATCH",
        )
