"""Lossless Hermes tool names and Vibe 3.2.9 structured context."""

import hashlib
import json
import re
from vibe_bridge.context_handoff import prepare_context, image_content_blocks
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
    blocks = image_content_blocks(ctx.current_user)
    text = "".join(b["text"] for b in blocks if b["type"] == "text")
    if re.match(r"\s*(/|\$[a-zA-Z_])", text):
        raise CLIError("Expected a prompt, not a command or skill")
    images = any(b["type"] == "image" for b in blocks) or any(
        b["type"] == "image"
        for row in ctx.history
        if isinstance(row.get("content"), list)
        for b in image_content_blocks(row["content"])
    )
    if images and model != "mistral-5-0-flash":
        raise CLIError("Image support is not verified for the selected model")
    prompt = [
        b
        if b["type"] == "text"
        else dict(
            type="image",
            attachment=dict(
                source=dict(kind="inline", data=b["data"]),
                alias="image",
                mimeType=b["mimeType"],
            ),
        )
        for b in blocks
    ]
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
    routing = "Do not use Vibe native tools, search_tool_functions or run_typescript. "
    if names:
        routing += "Call only these Hermes tools directly, using their exact names: "
        routing += ", ".join(names)
    else:
        routing += "Do not call any tools."
    return dict(
        recovered=[
            tool_call_identity(name, args) for _, name, args in ctx.recovered_tool_calls
        ],
        system=ctx.system + "\n\nHermes tool routing: " + routing,
        history=ctx.history,
        prompt=prompt,
        images=images,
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
