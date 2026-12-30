"""Lossless Hermes tool names and Vibe 3.2.9 structured context."""

import hashlib
import json
import re
from vibe_bridge.context_handoff import prepare_context
from vibe_bridge.tool_identity import tool_call_identity
from . import CLIError


def alias(name):
    if not isinstance(name, str) or not name:
        raise CLIError("Invalid tool name")
    if re.fullmatch(r"[a-zA-Z0-9_-]{1,57}", name):
        return "hermes_" + name
    return "hermes_" + hashlib.sha256(name.encode()).hexdigest()[:48]


def request(messages, model, tools, choice, effort):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", model) or choice not in (
        None,
        "auto",
        "none",
    ):
        raise CLIError("Unsupported model or tool choice")
    if effort not in (None, "low", "medium", "high", "max"):
        raise CLIError("Unsupported reasoning effort")
    if not messages or messages[0]["role"] != "system":
        messages = [
            dict(role="system", content="You are a helpful assistant."),
            *messages,
        ]
    ctx = prepare_context(messages)
    if not isinstance(ctx.current_user, str) or re.match(
        r"\s*(/|\$[a-zA-Z_])", ctx.current_user
    ):
        raise CLIError("Expected text, not a command, skill or attachment")
    names, specs = {}, []
    for tool in [] if choice == "none" else tools or []:
        fn = tool["function"]
        name = alias(fn["name"])
        if name in names:
            raise CLIError("Duplicate tool")
        names[name] = fn["name"]
        specs.append(
            dict(
                namespace="hermes",
                name=name,
                modelAccess="direct",
                description=fn.get("description", ""),
                inputSchema=fn.get("parameters", {"type": "object", "properties": {}}),
            )
        )
    for row in ctx.history:
        if row["role"] == "tool":
            row["name"] = alias(row["name"])
        for call in row.get("tool_calls", []):
            fn = call["function"]
            fn["name"] = alias(fn["name"])
    return dict(
        recovered=[
            tool_call_identity(name, args) for _, name, args in ctx.recovered_tool_calls
        ],
        system=ctx.system,
        history=ctx.history,
        prompt=ctx.current_user,
        names=names,
        tools=specs,
        model=model,
        thinking="low" if effort == "medium" else effort,
    )


def result(req, capture):
    recovered = {tuple(identity) for identity in req["recovered"]}
    calls, ids = [], set()
    for item in capture.get("tool_calls") or []:
        cid = item.get("tool_call_id")
        name = req["names"].get(item.get("tool_name"))
        args = item.get("tool_input")
        if isinstance(args, str):
            args = json.loads(args)
        if (
            not name
            or not isinstance(cid, str)
            or not cid
            or cid in ids
            or not isinstance(args, dict)
        ):
            raise CLIError("Invalid or undeclared Vibe tool call")
        if tool_call_identity(name, args) in recovered:
            raise CLIError("Repeated completed tool operation")
        ids.add(cid)
        calls.append(
            dict(
                id=cid,
                type="function",
                function=dict(name=name, arguments=json.dumps(args)),
            )
        )
    text = capture.get("response_text") or ""
    if not calls and not text.strip():
        raise CLIError("Empty Vibe response")
    return dict(content=text or None, tool_calls=calls or None)
