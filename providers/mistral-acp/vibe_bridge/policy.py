"""Experimental configuration, not an authority boundary.

Stock Vibe 3.2.9 does not expose the harness programmatic-tool-calling switch
through this ACP path. Until a separate boundary is proven, refuse execution.
"""


import re


MINIMAL_HARNESS_PROMPT = True


class UnsupportedVibe(RuntimeError):
    pass


def checked_policy(version: str, *, bridge_tools=(), native_names=(), for_execution: bool = False) -> dict:
    if version != '3.2.9':
        raise UnsupportedVibe('Vibe version not reviewed')
    if for_execution:
        raise UnsupportedVibe('native execution boundary is unverified')
    names = list(bridge_tools)
    if any(not isinstance(name, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}', name) for name in names):
        raise UnsupportedVibe('invalid bridge tool name')
    if len({name.lower() for name in names}) != len(names):
        raise UnsupportedVibe('ambiguous bridge tool names')
    # Qualified identities are for ACP attribution. Keep the flat Vibe denylist.
    native = list(native_names)
    if any(not valid_native_name(name) or name.rsplit('.', 1)[-1] not in native for name in native):
        raise UnsupportedVibe('invalid native tool name')
    native = [name for name in native if '.' not in name]
    enabled = ['hermes_' + name for name in names]
    if {name.lower() for name in native} & {name.lower() for name in enabled}:
        raise UnsupportedVibe('native denylist conflicts with bridge tool')
    return {
        'enabled_tools': enabled,
        # An empty allowlist means "all" to Vibe; deny all if no bridge tools.
        'disabled_tools': sorted(set(native)) if names else ['*'],
        'enable_mcp': bool(names),
        'enable_subagents': False,
        'enable_background_processes': False,
        'enable_connectors': False,
        'include_commit_signature': False,
        # Keep session creation and the imported plugin lock on the same
        # reviewed defaults, independent of upstream experiment rollouts.
        'experimental_target_runtime': False,
        'experimental_minimal_harness_prompt': MINIMAL_HARNESS_PROMPT,
    }


def valid_native_name(name):
    return (isinstance(name, str) and len(name) <= 80
            and re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)*', name) is not None)
