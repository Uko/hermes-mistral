"""Strict Vibe hook. A second pre_llm cannot acquire the one-shot marker."""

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
    if kind == "pre_tool":
        allowed = {"hermes." + name for name in req["names"]}
        if event.get("tool_name") not in allowed:
            try:
                with (root / "denied").open("x") as marker:
                    marker.write(safe_name(event.get("tool_name")))
            except FileExistsError:
                pass
            return False
        return True
    if kind == "pre_llm" and event.get("model") != req["model"]:
        return False
    if kind not in ("pre_llm", "post_llm"):
        return False
    with (root / kind).open("x") as f:
        json.dump(event if kind == "post_llm" else True, f)
    return True


if __name__ == "__main__":
    if not guard(Path("/tmp"), json.load(sys.stdin)):
        print(json.dumps(dict(decision="deny", reason="Unexpected inference or tool")))
