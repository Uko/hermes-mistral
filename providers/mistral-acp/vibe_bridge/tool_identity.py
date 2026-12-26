"""Canonical identity for detecting repeated structured tool calls."""
import json


def tool_call_identity(name, arguments):
    """Return a stable (name, canonical JSON) identity for a tool call."""
    if not isinstance(name, str) or not name:
        raise ValueError('invalid tool name')
    value = json.loads(arguments) if isinstance(arguments, str) else arguments
    canonical = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return name, canonical
