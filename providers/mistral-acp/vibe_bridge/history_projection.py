"""Project Hermes wire messages onto the pinned Vibe history-input contract.

Known transport/bookkeeping metadata is removed. Model-facing content and tool
semantics are preserved; unknown fields and unrepresentable content fail closed.
The input messages are never mutated.
"""
import copy
import json


# Fields Hermes documents as request/persistence bookkeeping rather than content.
_BOOKKEEPING_FIELDS = frozenset({
    'timestamp', 'message_id', 'platform_message_id', 'message_uid', 'observed',
    'tool_name', 'data_use', 'effect_disposition', 'display_kind', 'display_metadata',
    'finish_reason', 'reasoning', 'reasoning_content', 'reasoning_details',
    'codex_reasoning_items', 'codex_message_items',
    '_db_persisted', '_row_id', '_submit_row_session_id', '_db_row_snapshot',
    '_canonical_row', '_restored_from_store', '_tool_write_retry', '_projected_orphan',
    '_tool_call_uid', '_tool_call_uids', '_absorbed_message_uids', '_absorbed_row_ids',
    '_merged_turn_prefix', '_merged_turn_spans', '_merged_durable_rows',
    '_unnamed_durable_rows', '_retired_durable_rows', '_turn_token', '_compressed_summary',
})
_CONTENT_SIDECAR_FIELDS = frozenset({
    'anthropic_content_blocks', 'bedrock_content_blocks', '_anthropic_content_blocks',
})
_TOOL_CALL_METADATA_FIELDS = frozenset({
    'call_id', 'response_item_id', 'extra_content', '_codex_output_index',
})
_FUNCTION_METADATA_FIELDS = frozenset({'thought_signature'})


class ProjectionError(ValueError):
    pass


def compatible_tool_arguments(arguments):
    """Match Vibe's Mistral adapter: valid non-object JSON becomes an empty object.

    Object JSON retains its original bytes. Malformed JSON is left for the existing
    importer validation rather than silently repaired here.
    """
    try:
        value = json.loads(arguments)
    except (TypeError, ValueError):
        return arguments
    return arguments if isinstance(value, dict) else '{}'


def _identifier_variants(value):
    if not isinstance(value, str):
        return frozenset()
    value = value.strip()
    if not value:
        return frozenset()
    return frozenset({value, *(part.strip() for part in value.split('|') if part.strip())})


def _call_id(call):
    for key in ('call_id', 'id'):
        value = call.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().split('|', 1)[0].strip()
    return ''


def _project_tool_call(call):
    if not isinstance(call, dict):
        raise ProjectionError('unsupported tool call')
    unknown = set(call) - {'id', 'call_id', 'type', 'function'} - _TOOL_CALL_METADATA_FIELDS
    if unknown:
        raise ProjectionError('unsupported tool call fields')
    if call.get('type') != 'function':
        raise ProjectionError('unsupported tool call type')
    function = call.get('function')
    if not isinstance(function, dict):
        raise ProjectionError('invalid tool function')
    unknown = set(function) - {'name', 'arguments'} - _FUNCTION_METADATA_FIELDS
    if unknown:
        raise ProjectionError('unsupported tool function fields')
    cid = _call_id(call)
    name = function.get('name')
    arguments = function.get('arguments')
    if not cid or not isinstance(name, str) or not name or not isinstance(arguments, str):
        raise ProjectionError('invalid tool call')
    try:
        json.loads(arguments)
    except (TypeError, ValueError) as exc:
        raise ProjectionError('invalid tool arguments JSON') from exc
    return {
        'id': cid,
        'type': 'function',
        'function': {'name': name, 'arguments': compatible_tool_arguments(arguments)},
    }


def _content(message):
    sidecar = message.get('api_content')
    if sidecar is not None:
        if message.get('role') not in {'user', 'assistant'} or not isinstance(sidecar, str) or not sidecar:
            raise ProjectionError('unsupported api_content')
        return sidecar
    return copy.deepcopy(message.get('content'))


def project_history_message(message):
    """Return one Vibe-compatible history row or raise ProjectionError."""
    if not isinstance(message, dict):
        raise ProjectionError('invalid message')
    role = message.get('role')
    if role not in {'user', 'assistant', 'tool'}:
        raise ProjectionError('unsupported history role')
    allowed = {'role', 'content', 'api_content'} | _BOOKKEEPING_FIELDS | _CONTENT_SIDECAR_FIELDS
    allowed |= {'tool_calls'} if role == 'assistant' else set()
    allowed |= {'tool_call_id', 'name'} if role == 'tool' else set()
    unknown = set(message) - allowed
    if unknown or any(key in message for key in _CONTENT_SIDECAR_FIELDS):
        raise ProjectionError('unsupported message fields')

    content = _content(message)
    if role == 'assistant':
        calls = message.get('tool_calls', [])
        if not isinstance(calls, list):
            raise ProjectionError('unsupported tool calls')
        projected_calls = [_project_tool_call(call) for call in calls]
        if not isinstance(content, str) and not (content is None and projected_calls):
            raise ProjectionError('unsupported message content')
        row = {'role': role, 'content': content}
        if projected_calls:
            row['tool_calls'] = projected_calls
        return row
    if role == 'tool':
        if isinstance(content, list):
            from vibe_bridge.context_handoff import image_content_blocks
            try:
                image_content_blocks(content)
            except ValueError as exc:
                raise ProjectionError('unsupported message content') from exc
        elif not isinstance(content, str):
            raise ProjectionError('unsupported message content')
        variants = _identifier_variants(message.get('tool_call_id'))
        if not variants:
            raise ProjectionError('tool result missing identifier')
        row = {'role': role, 'tool_call_id': message['tool_call_id'], 'content': content}
        if 'name' in message:
            if not isinstance(message['name'], str) or not message['name']:
                raise ProjectionError('invalid tool result name')
            row['name'] = message['name']
        return row
    return {'role': role, 'content': content}


def _call_aliases(call):
    aliases = set()
    for key in ('call_id', 'id', 'response_item_id'):
        aliases.update(_identifier_variants(call.get(key)))
    return aliases


def project_history(messages):
    if not isinstance(messages, list):
        raise ProjectionError('history must be a list')
    projected = [project_history_message(message) for message in messages]
    unresolved = []
    aliases = {}
    explicit_match_seen = False
    for source, row in zip(messages, projected):
        role = source.get('role')
        if role == 'assistant':
            if unresolved:
                raise ProjectionError('incomplete tool calls')
            calls = row.get('tool_calls', [])
            unresolved.extend(calls)
            aliases = {}
            explicit_match_seen = False
            for call, original in zip(calls, source.get('tool_calls', [])):
                for alias in _call_aliases(original):
                    previous = aliases.get(alias)
                    current = (call['id'], call['function']['name'])
                    if previous is not None and previous != current:
                        raise ProjectionError('ambiguous tool call alias')
                    aliases[alias] = current
            continue
        if role != 'tool':
            if unresolved:
                raise ProjectionError('incomplete tool calls')
            aliases = {}
            explicit_match_seen = False
            continue
        if not unresolved:
            raise ProjectionError('unmatched tool result')
        variants = _identifier_variants(source.get('tool_call_id'))
        matches = {aliases[variant] for variant in variants if variant in aliases}
        outstanding = {
            (call['id'], call['function']['name'])
            for call in unresolved
        }
        candidates = matches & outstanding
        if len(matches) > 1 or len(candidates) > 1:
            raise ProjectionError('ambiguous tool result alias')
        if len(candidates) == 1:
            cid, name = candidates.pop()
            call = next(call for call in unresolved if call['id'] == cid and call['function']['name'] == name)
            explicit_match_seen = True
        elif not matches and not explicit_match_seen:
            # Hermes can hash call_id and response_item_id aliases independently.
            # Tool results for one assistant group arrive in call order; never use
            # this fallback after explicit results establish a different order.
            call = unresolved[0]
        else:
            raise ProjectionError('ambiguous tool result alias')
        if call is None:
            raise ProjectionError('unmatched tool result')
        row['tool_call_id'] = call['id']
        row['name'] = call['function']['name']
        unresolved.remove(call)
    if unresolved:
        raise ProjectionError('incomplete tool calls')
    return projected
