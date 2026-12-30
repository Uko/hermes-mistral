"""Opt-in: two real, billable Vibe calls; no external tool execution."""

import argparse
import json
import secrets
from pathlib import Path
from unittest.mock import patch
from mistral_cli import register


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vibe", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    args = parser.parse_args()
    settings = {k: str(v.resolve(strict=True)) for k, v in vars(args).items()}
    profile = register()
    with patch("mistral_cli.profile.load_settings", return_value=settings):
        client = profile.create_client()
    messages = [
        dict(
            role="system",
            content="Use the provided lookup tool once. Reply with only its result.",
        ),
        dict(
            role="user",
            content="Call lookup with no arguments and tell me the receipt.",
        ),
    ]
    tools = [
        dict(
            type="function",
            function=dict(
                name="lookup",
                description="Return the receipt.",
                parameters=dict(
                    type="object", properties={}, additionalProperties=False
                ),
            ),
        )
    ]
    opts = dict(
        model="mistral-5-0-flash",
        messages=messages,
        tools=tools,
        reasoning_effort="low",
    )
    first = client.chat.completions.create(**opts)
    msg = first.choices[0].message
    (call,) = msg.tool_calls
    assert call.function.name == "lookup" and json.loads(call.function.arguments) == {}
    print("One declared tool call; usage:", first.usage.total_tokens, flush=True)
    receipt = secrets.token_hex(6)
    messages.extend(
        [
            dict(
                role="assistant",
                content=msg.content,
                tool_calls=[call.model_dump(exclude_none=True)],
            ),
            dict(role="tool", tool_call_id=call.id, content=receipt),
        ]
    )
    chunks = list(client.chat.completions.create(**opts, stream=True))
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert receipt in "".join(c.choices[0].delta.content or "" for c in chunks)
    print(
        "Structured tool receipt recovered; chunks:",
        len(chunks),
        "usage:",
        chunks[-1].usage.total_tokens,
    )


if __name__ == "__main__":
    main()
