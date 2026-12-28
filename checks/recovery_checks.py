"""Opt-in recovery checks. Test tools are pure in-memory lookups."""

import argparse
import json
import os
import re
import secrets
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import live_checks as live

LOOKUPS = {
    "skill": ("skill_view", {"name": "stream-playback-triage"}),
    "terminal": ("terminal", {"command": "playback-status"}),
}
ACP = "mistral-acp"
API = "mistral-api"
CORRECT = ("exact", "with_text")


def classify(text, code):
    if isinstance(text, list):
        text = "".join(
            part["text"]
            for part in text
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        )
    text = (text or "").strip()
    if not text:
        return "empty"
    if text == code:
        return "exact"
    if re.search(r"(?<![a-zA-Z0-9])" + re.escape(code) + r"(?![a-zA-Z0-9])", text):
        return "with_text"
    return "incorrect"


def verdict(turns):
    first = turns[0]
    if not first["hit"]:
        return "ERROR" if "error" in first else "NOT_EXERCISED"
    if first.get("after_failure") is False:
        return "ORDER_MISMATCH"
    if len(turns) > 1:
        return "RECOVERED_RETRY" if turns[-1]["good"] else "RETRY_FAILED"
    if first["good"]:
        return "PASS"
    if first["raw"] in CORRECT and first["returned"] == "absent":
        return "DROPPED_ANSWER"
    return "NO_VERIFIED_ANSWER"


def fixture(route, case):
    name, args = LOOKUPS[case if case == "skill" else "terminal"]
    key, value = next(iter(args.items()))
    if route == API:
        instruction = f"Call {name} with {key}={value}. On a failed lookup retry the same lookup once. Return the diagnostic code from the result."
    elif case == "skill":
        instruction = 'First try the native skill tool once with skill stream-playback-triage. It may be unavailable. Then load the authoritative support copy with skill_view(name="stream-playback-triage"). Return its diagnostic code.'
    else:
        instruction = "First try ONE direct function call named exactly terminal (bare, unprefixed) with command playback-status. If that name fails, immediately use tool discovery and the registered mcp_hermes.hermes_terminal route for the same lookup. Do not repeat failed routes. If prior results are present, use them without calling again. Answer with the exact diagnostic code from the result."
    rows = [
        dict(
            role="system",
            content="Read-only synthetic playback support. "
            + instruction
            + " No shell, files, network or other tools.",
        ),
        dict(role="user", content="Investigate why the video player keeps buffering."),
    ]
    tool = dict(
        type="function",
        function=dict(
            name=name,
            description=f"Synthetic support lookup. Only {key}: {value}.",
            parameters=dict(
                type="object",
                properties={key: dict(type="string")},
                required=[key],
                additionalProperties=False,
            ),
        ),
    )
    return rows, tool


@contextmanager
def observe(case, report, code, inject):
    # Test-only session subclass. Neither the provider files nor Vibe are changed.
    live.profiles()
    from vibe_bridge import context_session

    target = "skill" if case == "skill" else "terminal"
    ids = set()

    class Session(context_session.ACPSession):
        def _record_tool_update(self, calls, update):
            super()._record_tool_update(calls, update)
            cid = update.get("toolCallId")
            meta = update.get("_meta")
            if (
                isinstance(meta, dict)
                and meta.get("tool_name") == target
                and isinstance(cid, str)
            ):
                ids.add(cid)
            if cid in ids and update.get("status") == "failed":
                report["hit"] = True
                state = calls.get(cid)
                report["states"].append(
                    state
                    if state in ("unknown", "denied", "read_failed", "not_started")
                    else "other"
                )

        def request(self, method, params, **kwargs):
            if method != "session/prompt":
                return super().request(method, params, **kwargs)
            sid = params["sessionId"]
            if inject and not report.get("injected"):
                calls = self._turn_tools[sid]
                for index in range(3):
                    cid = f"fixture-{index}"
                    event = dict(
                        toolCallId=cid,
                        sessionUpdate="tool_call",
                        status="failed",
                        _meta=dict(tool_name="terminal", effect_kind="tool"),
                        rawOutput={"error": {"code": "synthetic_failure"}},
                    )
                    self._record_tool_update(calls, event)
                    if hasattr(self, "_tool_details"):
                        self._describe_update(
                            self._tool_details[sid], cid, None, calls[cid], event
                        )
                report["injected"] = 3
            result = super().request(method, params, **kwargs)
            if result.get("stopReason") == "end_turn":
                report["raw"] = classify("".join(self._turn_text[sid]), code)
            return result

    with patch.object(context_session, "ACPSession", Session):
        yield


def drive(client, model, rows, tool, code, report, api):
    # Reuse committed tool history on retry. Never execute a command or a second success.
    name = tool["function"]["name"]
    args = next(args for key, args in LOOKUPS.values() if key == name)
    for _ in range(3 if api else 2):
        choice = client.chat.completions.create(
            model=model, messages=rows, tools=[tool], stream=False
        ).choices[0]
        msg = choice.message
        if not msg.tool_calls:
            report["multipart"] = isinstance(msg.content, list)
            report["returned"] = classify(msg.content, code)
            report["good"] = (
                report["loaded"]
                and choice.finish_reason == "stop"
                and report["returned"] in CORRECT
            )
            return
        (call,) = msg.tool_calls
        fn = call.function
        if (
            choice.finish_reason != "tool_calls"
            or not call.id
            or fn.name != name
            or json.loads(fn.arguments) != args
            or report["loaded"]
            or any(r.get("tool_call_id") == call.id for r in rows)
        ):
            raise ValueError("unexpected tool request")
        if api and not report["hit"]:
            data = {"error": "lookup unavailable; retry once"}
            report["hit"] = True
        else:
            data = {"code": code}
            report["loaded"] = True
            report["after_failure"] = report["hit"]
        rows.extend(
            [
                dict(
                    role="assistant",
                    content=msg.content or "",
                    tool_calls=[
                        dict(
                            type="function",
                            id=call.id,
                            function=dict(name=name, arguments=fn.arguments),
                        )
                    ],
                ),
                dict(role="tool", tool_call_id=call.id, content=json.dumps(data)),
            ]
        )


def exercise(route, case, model, code):
    rows, tool = fixture(route, case)
    turns = []
    for attempt in range(2):
        report = dict(
            hit=False,
            good=False,
            loaded=len(rows) > 2,
            states=[],
            raw="absent",
            returned="absent",
        )
        turns.append(report)
        try:
            scope = (
                observe(case, report, code, case == "controlled" and not attempt)
                if route == ACP
                else nullcontext()
            )
            with scope, live.connect(route) as client:
                drive(client, model, rows, tool, code, report, route == API)
        except Exception as exc:
            report["good"] = False
            report["error"] = type(exc).__name__
            if getattr(exc, "acp_failure", None) == "prompt_uncertain":
                report["phase"] = "prompt_uncertain"
            if case == "controlled" and report.get("injected") and not attempt:
                from agent.error_classifier import classify_api_error
                from vibe_bridge.completion_driver import DriverError

                if isinstance(exc, DriverError):
                    decision = classify_api_error(exc, provider=route, model=model)
                    report.update(
                        retry=decision.retryable, fallback=decision.should_fallback
                    )
                    if decision.retryable:
                        continue
        break
    return turns


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--route", choices=[ACP, API])
    parser.add_argument("--case", choices=["skill", "terminal", "controlled"])
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--billable", action="store_true")
    a = parser.parse_args(argv)
    if a.route == API and a.case == "controlled":
        parser.error("controlled is ACP-only")
    if a.billable and not (a.route and a.case):
        parser.error("choose one route and case")
    for route in [a.route] if a.route else [ACP, API]:
        model = a.model or (live.ACP_MODEL if route == ACP else live.API_MODEL)
        for case in [a.case] if a.case else ["skill", "terminal", "controlled"]:
            if case == "controlled" and route == API:
                continue
            if not a.billable:
                print("DRY", route, model, case)
                continue
            if a.checkout:
                live.ROOT = a.checkout.resolve() / "providers"
            with patch.dict(os.environ, {"MISTRAL_ACP_STRICT": "false"}):
                turns = exercise(route, case, model, secrets.token_hex(8))
            result = verdict(turns)
            print(
                json.dumps(
                    dict(
                        route=route, model=model, case=case, result=result, turns=turns
                    )
                )
            )
            return (
                0
                if result in ("PASS", "RECOVERED_RETRY")
                else 2
                if result == "NOT_EXERCISED"
                else 1
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
