"""Strict Vibe hook. Each authorized turn has its own one-shot inference markers."""

import json
from pathlib import Path
import sys
import re


def safe_name(value):
    if isinstance(value, str) and re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_.-]{0,127}", value
    ):
        return value
    return "<unidentified>"


def guard(root, event):
    req = json.loads((root / "request").read_text())
    kind = event["hook_event_name"]
    suffix = "2" if (root / "correcting").exists() else ""
    if kind == "pre_tool":
        allowed = {"hermes." + name for name in req["names"]}
        if event.get("tool_name") not in allowed:
            try:
                with (root / ("denied" + suffix)).open("x") as marker:
                    marker.write(safe_name(event.get("tool_name")))
                if not suffix:
                    with (root / "denied_id").open("x") as f:
                        json.dump(event.get("tool_call_id"), f)
            except FileExistsError:
                (root / "multiple").touch()
            return False
        return True
    if kind == "pre_llm" and event.get("model") != req["model"]:
        return False
    if kind not in ("pre_llm", "post_llm"):
        return False
    with (root / (kind + suffix)).open("x") as f:
        json.dump(event if kind == "post_llm" else True, f)
    return True


if __name__ == "__main__":
    if not guard(Path("/tmp"), json.load(sys.stdin)):
        print(
            json.dumps(
                dict(
                    decision="deny",
                    reason="Denied before execution. Only use advertised Hermes tools directly.",
                )
            )
        )
