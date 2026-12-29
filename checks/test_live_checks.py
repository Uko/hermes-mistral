import contextlib
import io
import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch


class LiveChecks(unittest.TestCase):
    def test_default_costs_nothing(self):
        import live_checks as checks

        with (
            patch.object(checks, "connect", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()) as buffer,
        ):
            self.assertEqual(checks.main([]), 0)
        for route in ("mistral-api", "mistral-acp"):
            self.assertIn(route, buffer.getvalue())

    def test_multipart_history_and_final_answer_require_exact_visible_text(self):
        import live_checks as checks

        def create(**kw):
            parts = [
                {"type": "text", "text": "ab"},
                {"type": "thinking", "text": "hidden"},
                {"type": "text", "text": "cd"},
            ]
            if kw["stream"]:
                return [NS(choices=[NS(delta=NS(content=parts), finish_reason="stop")])]
            return NS(choices=[NS(message=NS(content=parts, tool_calls=[]), finish_reason="stop")])

        client = NS(chat=NS(completions=NS(create=create)))
        for case in ("history", "chain"):
            with self.subTest(case=case):
                self.assertEqual(checks.exercise(client, "test", case, "abcd", []), 0)
                with self.assertRaises(checks.Mismatch):
                    checks.exercise(client, "test", case, "ab", [])

    def test_chained_results_and_no_fallback(self):
        import live_checks as checks

        calls = []

        def create(**kw):
            calls.append(kw["model"])
            rows = kw["messages"]
            tools = [json.loads(r["content"]) for r in rows if r["role"] == "tool"]
            if len(tools) == 3:
                message = NS(content=tools[-1]["answer"], tool_calls=None)
                return NS(choices=[NS(message=message, finish_reason="stop")])
            arg = "start" if not tools else tools[-1]["next"]
            fn = NS(name="fixture_lookup", arguments=json.dumps({"key": arg}))
            message = NS(
                content=None, tool_calls=[NS(function=fn, id="abcdefg0" + str(len(tools)))]
            )
            return NS(choices=[NS(message=message, finish_reason="tool_calls")])

        def connect(*args):
            return contextlib.nullcontext(NS(chat=NS(completions=NS(create=create))))

        with patch.object(checks, "connect", connect), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(checks.main(["--billable", "--case", "recovery"]), 0)
        self.assertEqual(calls, ["mistral-5-0-flash"] * 4 + ["mistral-5-flash"] * 4)

    def test_errors_and_wrong_answers_fail_without_leaking_text(self):
        import live_checks as checks

        def create(**kw):
            if kw["model"] == "api-test":
                raise RuntimeError("PRIVATE")
            return NS(
                choices=[NS(finish_reason="stop", message=NS(content="PRIVATE", tool_calls=[]))]
            )

        client = NS(chat=NS(completions=NS(create=create)))
        with (
            patch.object(checks, "connect", return_value=contextlib.nullcontext(client)),
            contextlib.redirect_stdout(io.StringIO()) as buf,
        ):
            self.assertEqual(
                checks.main(["--billable", "--case", "recovery", "--api-model", "api-test"]), 1
            )
        self.assertNotIn("PRIVATE", buf.getvalue())
        self.assertEqual(buf.getvalue().count("FAIL"), 2)

    def test_candidate_factories_with_offline_transports(self):
        import live_checks as checks
        import os
        import sys

        routes = checks.profiles()
        from vibe_bridge.broker import Bridge
        from vibe_bridge.context_handoff import BoundContext, prepare_context
        from vibe_bridge.completion_driver import CompletionDriver
        from vibe_bridge import provider_profile as acp

        api = sys.modules["vibe_provider"]

        @contextlib.contextmanager
        def services(tools, **kwargs):
            broker = Bridge([tool["name"] for tool in tools])

            @contextlib.contextmanager
            def session(rows, model):
                def prompt(sid, text, **kw):
                    if not tools:
                        return rows[1]["content"].split()[-1], "end_turn"
                    key = "start"
                    for _ in range(10):
                        row = json.loads(broker.call("fixture_lookup", {"key": key}, timeout=5))
                        if "answer" in row:
                            return row["answer"], "end_turn"
                        key = row["next"]
                    raise AssertionError("excess calls")

                peer = NS(prompt=prompt)
                yield NS(
                    session=peer, sid="s", guard=BoundContext(prepare_context(rows), peer, "s")
                )

            try:
                yield NS(broker=broker, session_factory=session)
            finally:
                broker.close()

        def sdk(**kw):
            rows = kw["messages"]
            tools = [json.loads(r["content"]) for r in rows if r["role"] == "tool"]
            if kw.get("stream"):
                return CompletionDriver._completion(
                    kw["model"], rows[1]["content"].split()[-1], None, True
                )
            if tools and "answer" in tools[-1]:
                return CompletionDriver._completion(kw["model"], tools[-1]["answer"], None, False)
            key = tools[-1]["next"] if tools else "start"
            fn = NS(name="fixture_lookup", arguments=json.dumps({"key": key}))
            call = NS(id="test" + str(len(tools)), function=fn)
            return CompletionDriver._completion(kw["model"], None, [call], False)

        with (
            patch.dict(os.environ, MISTRAL_VIBE_API_KEY="synthetic"),
            patch.object(
                acp.VibeBridgeProfile,
                "resolve_api_key_secret",
                return_value=("synthetic", "fixture"),
            ),
            patch.object(
                acp, "load_settings", return_value=dict(vibe="/offline", python="/offline")
            ),
            patch.object(acp, "turn_services", services),
            patch.object(api, "dedicated_key", return_value="synthetic"),
            patch.object(
                type(routes["mistral-api"]), "fetch_models", return_value=["mistral-5-flash"]
            ),
            patch("openai.OpenAI") as client,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            client.return_value.chat.completions.create.side_effect = sdk
            self.assertEqual(checks.main(["--billable"]), 0, output.getvalue())
            self.assertEqual(output.getvalue().count("PASS"), 6)
            self.assertEqual(client.return_value.chat.completions.create.call_count, 16)

    def test_no_implicit_billing_or_model_substitution(self):
        import live_checks as checks

        with (
            patch.object(checks, "connect", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(checks.main(["--case", "history", "--acp-model", "acp-test"]), 0)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                checks.main(["--bill"])
        self.assertIn("mistral-acp acp-test", output.getvalue())
        self.assertIn("mistral-api mistral-5-flash", output.getvalue())
