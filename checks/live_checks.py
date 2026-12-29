"""Manual paired connector checks. No inference without --billable."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import secrets
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1] / "providers"
ACP_MODEL = "mistral-5-0-flash"
API_MODEL = "mistral-5-flash"
CASES = ("history", "recovery", "chain")
TOOL = {
    "type": "function",
    "function": {
        "name": "fixture_lookup",
        "description": "Read one synthetic incident record by key.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
    },
}


def profiles():
    # Pin to the candidate checkout, not the installed gateways or a fallback.
    for name in ("mistral-acp", "mistral-api"):
        path = str(ROOT / name)
        if path not in sys.path:
            sys.path.insert(0, path)
    import vibe_provider as api
    from vibe_bridge import provider_profile as acp

    if (
        Path(api.__file__).resolve() != ROOT / "mistral-api/vibe_provider.py"
        or Path(acp.__file__).resolve() != ROOT / "mistral-acp/vibe_bridge/provider_profile.py"
    ):
        raise RuntimeError("wrong checkout")
    return {"mistral-acp": acp.register(), "mistral-api": api.profile}


@contextmanager
def connect(route):
    profile = profiles()[route]
    if profile.name != route:
        raise RuntimeError("wrong route")
    if route == "mistral-acp":
        key, _ = profile.resolve_api_key_secret()
        if not key:
            raise RuntimeError("missing credential")
        owner = SimpleNamespace(api_key=key, interrupt=lambda **kw: None)
        client = profile.create_agent_client(owner)
    else:
        client = profile.create_client()
    try:
        yield client
    finally:
        if route == "mistral-acp":
            client.finish_turn()
        client.close()


class Mismatch(Exception):
    pass


def visible_text(text):
    if isinstance(text, list):
        text = "".join(
            part["text"]
            for part in text
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        )
    return text or ""


def exercise(client, model, case, answer, keys):
    rows = [
        dict(
            role="system",
            content="Follow the user exactly. Only use supplied tools. No commentary.",
        )
    ]
    if case == "history":
        rows.extend(
            [
                dict(role="user", content="Remember this case ID: " + answer),
                dict(role="assistant", content="Noted."),
                dict(role="user", content="Return only the previous case ID."),
            ]
        )
        stream = client.chat.completions.create(model=model, messages=rows, stream=True)
        parts, stop = [], None
        try:
            for frame in stream:
                for item in frame.choices:
                    if getattr(item.delta, "tool_calls", None):
                        raise Mismatch("unexpected_tool")
                    parts.append(visible_text(item.delta.content))
                    stop = item.finish_reason or stop
        finally:
            if hasattr(stream, "close"):
                stream.close()
        if stop != "stop" or "".join(parts).strip() != answer:
            raise Mismatch("history_stream")
        return 0

    rows.append(
        dict(
            role="user",
            content=(
                "Investigate a synthetic incident. Call fixture_lookup with key start. "
                "Follow each next key in order, including after an error. Never repeat a key. "
                "When you get answer, return only that value."
            ),
        )
    )
    seen = set()
    for step in range(len(keys) + 1):
        result = client.chat.completions.create(
            model=model, messages=rows, tools=[TOOL], stream=False
        )
        (choice,) = result.choices
        msg = choice.message
        if step == len(keys):
            if (
                choice.finish_reason != "stop"
                or msg.tool_calls
                or visible_text(msg.content).strip() != answer
            ):
                raise Mismatch("final_answer")
            return step
        if choice.finish_reason != "tool_calls" or len(msg.tool_calls or []) != 1:
            raise Mismatch("expected_one_call")
        call = msg.tool_calls[0]
        fn = call.function
        if (
            not call.id
            or call.id in seen
            or fn.name != "fixture_lookup"
            or json.loads(fn.arguments) != {"key": keys[step]}
        ):
            raise Mismatch("unexpected_or_repeated_call")
        seen.add(call.id)
        rows.append(
            dict(
                role="assistant",
                content=msg.content or "",
                tool_calls=[
                    dict(
                        id=call.id,
                        type="function",
                        function=dict(name=fn.name, arguments=fn.arguments),
                    )
                ],
            )
        )
        data = {"answer": answer} if step + 1 == len(keys) else {"next": keys[step + 1]}
        if case == "recovery" and step == 0:
            data["error"] = "record missing; use next replica"
        rows.append(dict(role="tool", tool_call_id=call.id, content=json.dumps(data)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--billable", action="store_true", help="Authorise real paid inference on both routes"
    )
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--acp-model", default=ACP_MODEL)
    parser.add_argument("--api-model", default=API_MODEL)
    args = parser.parse_args(argv)
    routes = {"mistral-acp": args.acp_model, "mistral-api": args.api_model}
    failed = False
    for case in [args.case] if args.case else CASES:
        answer = secrets.token_hex(6)
        depth = {"history": 0, "recovery": 3, "chain": 10}[case]
        keys = ["start"] + [secrets.token_hex(4) for _ in range(depth - 1)]
        for route, model in routes.items():
            label = f"{route} {model} {case}"
            if not args.billable:
                print("DRY", label, "max_client_calls=" + str(depth + 1))
                continue
            try:
                with connect(route) as client:
                    count = exercise(client, model, case, answer, keys)
                print("PASS", label, "tools=" + str(count), flush=True)
            except Exception as exc:
                failed = True
                # Do not echo peer text, credentials, prompts or tool arguments.
                reason = str(exc) if isinstance(exc, Mismatch) else type(exc).__name__
                print("FAIL", label, reason, flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
