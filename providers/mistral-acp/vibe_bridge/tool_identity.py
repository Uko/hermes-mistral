"""Canonical identity for detecting repeated structured tool calls."""
import json
import re


def catalogue(native_names, tools):
    """Both MCP wire spellings refer to the advertised Hermes tool."""
    tools = frozenset(tools)
    return frozenset(native_names) | tools | {'search_tool_functions'} | {
        prefix + tool for tool in tools for prefix in ('mcp_hermes.', 'mcp_hermes.hermes_')}


def tool_label(name):
    # No markup, mentions, control characters, arguments or raw errors.
    if isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.:-]{0,119}', name):
        return name
    return '[invalid identifier]'


def tool_call_identity(name, arguments):
    """Return a stable (name, canonical JSON) identity for a tool call."""
    if not isinstance(name, str) or not name:
        raise ValueError('invalid tool name')
    value = json.loads(arguments) if isinstance(arguments, str) else arguments
    canonical = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return name, canonical
