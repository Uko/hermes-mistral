"""Opt-in: two real, billable Vibe calls; no external tool execution."""

import argparse
import json
import secrets
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
from mistral_cli import register


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vibe", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument(
        "--warm", action="store_true", help="verify cold -> standby -> disposal"
    )
    args = parser.parse_args()
    settings = {
        k: str(v.resolve(strict=True)) for k, v in vars(args).items() if k != "warm"
    }
    if not args.warm:
        return check(settings)
    logger = logging.getLogger("mistral_cli.transport")
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.dict(
            os.environ,
            {
                "MISTRAL_CLI_POOL_DIR": tmp,
                "MISTRAL_CLI_POOL_SIZE": "1",
                "MISTRAL_CLI_IDLE_SECONDS": "45",
            },
        ),
    ):
        check(settings, Path(tmp))


def wait_ready(root):
    from vibe_bridge.warm_pool import docker

    for _ in range(100):
        ids = list(root.glob("*/idle-*/id"))
        if ids:
            assert len(ids) == 1
            slot = ids[0].parent
            cid = ids[0].read_text()
            assert not list((slot / "routes").iterdir())
            try:
                docker("exec", cid, "/usr/bin/test", "-S", "/tmp/claim.sock")
                return slot, cid
            except subprocess.CalledProcessError:
                pass
        time.sleep(1)
    raise RuntimeError("No ready CLI standby")


def check(settings, pool=None):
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
    if pool:
        from vibe_bridge.warm_pool import docker

        slot, cid = wait_ready(pool)
    chunks = list(client.chat.completions.create(**opts, stream=True))
    if pool:
        assert not slot.exists() and not docker("ps", "-q", "--filter", "id=" + cid)
        _, other = wait_ready(pool)
        assert other != cid
        for _ in range(70):
            if not docker("ps", "-q", "--filter", "id=" + other):
                break
            time.sleep(1)
        else:
            raise RuntimeError("CLI spare failed to expire")
        print("Single-use standby consumed; replacement expired", flush=True)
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
