"""Strict, version-specific conversion for Vibe's internal history importer.

This is an experimental component, not proof that resumed inference receives the
same context. Unknown message shapes fail rather than silently losing information.
"""
import json
from vibe.core.types import LLMMessage, Role, ToolCall, FunctionCall, ImageAttachment, InlineImageSource
from vibe_bridge.context_handoff import image_content_blocks, ContextError
from vibe_bridge.history_projection import compatible_tool_arguments

class HistoryError(ValueError):
    pass


def to_vibe_history(rows):
    if not isinstance(rows, list):
        raise HistoryError('history must be a list')
    result=[]
    calls={}
    unresolved=[]
    for row in rows:
        if not isinstance(row, dict):
            raise HistoryError('invalid message')
        role=row.get('role')
        if role not in {'user','assistant','tool'}:
            raise HistoryError('unsupported history role')
        allowed={'role','content'} | ({'tool_calls'} if role=='assistant' else set()) | ({'tool_call_id','name'} if role=='tool' else set())
        if set(row)-allowed:
            raise HistoryError('unsupported message fields')
        content=row.get('content')
        if role == 'tool' and isinstance(content,list):
            try: tool_blocks=image_content_blocks(content)
            except ContextError as exc: raise HistoryError('unsupported message content') from exc
        elif role != 'user' and not isinstance(content,str) and not (role=='assistant' and content is None and row.get('tool_calls')):
            raise HistoryError('unsupported message content')
        if role=='user':
            if unresolved: raise HistoryError('incomplete previous tool calls')
            calls={}
            try: blocks=image_content_blocks(content)
            except ContextError as exc: raise HistoryError('unsupported message content') from exc
            text=next((b['text'] for b in blocks if b['type']=='text'), '')
            images=[ImageAttachment(source=InlineImageSource(data=b['data']), alias='image', mime_type=b['mimeType']) for b in blocks if b['type']=='image']
            result.append(LLMMessage(role=Role.user,content=text,images=images or None))
        elif role=='assistant':
            if unresolved: raise HistoryError('incomplete previous tool calls')
            calls={}
            converted=[]
            for call in row.get('tool_calls',[]):
                if not isinstance(call,dict) or set(call)!={'id','type','function'} or call['type']!='function':
                    raise HistoryError('unsupported tool call')
                cid, fn=call['id'],call['function']
                if not isinstance(cid,str) or not cid or cid in calls or not isinstance(fn,dict) or set(fn)!={'name','arguments'}:
                    raise HistoryError('invalid tool call')
                name,args=fn['name'],fn['arguments']
                if not isinstance(name,str) or not name or not isinstance(args,str):
                    raise HistoryError('invalid tool function')
                try: json.loads(args)
                except (ValueError,TypeError) as exc: raise HistoryError('invalid tool arguments') from exc
                args=compatible_tool_arguments(args)
                calls[cid]=name; unresolved.append(cid)
                converted.append(ToolCall(id=cid,function=FunctionCall(name=name,arguments=args)))
            result.append(LLMMessage(role=Role.assistant,content=content,tool_calls=converted or None))
        else:
            cid=row.get('tool_call_id')
            if not isinstance(cid,str) or cid not in unresolved or ('name' in row and row['name']!=calls[cid]):
                raise HistoryError('unmatched tool result')
            unresolved.remove(cid)
            if isinstance(content,list):
                text=next((b['text'] for b in tool_blocks if b['type']=='text'), '')
                images=[ImageAttachment(source=InlineImageSource(data=b['data']),alias='image',mime_type=b['mimeType']) for b in tool_blocks if b['type']=='image']
                result.append(LLMMessage(role=Role.tool,tool_call_id=cid,name=calls[cid],content=text,images=images or None))
            else:
                result.append(LLMMessage(role=Role.tool,tool_call_id=cid,name=calls[cid],content=content))
    if unresolved: raise HistoryError('incomplete tool calls')
    return result


def export_history(rows, *, source_root):
    """Export through pinned Vibe, retaining tool images its legacy exporter omits."""
    from vibe.core.session.session_interop import export_messages_to_interop_history
    converted=to_vibe_history(rows)
    exported=export_messages_to_interop_history(converted,source_root=source_root)
    for message,row in zip(converted,exported):
        if message.role != Role.tool or not message.images:
            continue
        row['content'].extend({
            'type':'image',
            'data':image.source.data,
            'mimeType':image.mime_type,
        } for image in message.images if isinstance(image.source,InlineImageSource))
    return exported


async def import_history(rows, *, source_session_id, cwd, save_dir):
    from pathlib import Path
    from vibe._experimental_harness import create_experimental_harness_host
    from mistralai_vibe_local_harness.vibe import ExternalCommittedHistory
    if not isinstance(source_session_id,str) or not source_session_id:
        raise HistoryError('source session identity required')
    root=Path(cwd)
    if not root.is_absolute():
        raise HistoryError('absolute working directory required')
    history=export_history(rows,source_root=root)
    host=create_experimental_harness_host()
    host.configure_storage(save_dir)
    try:
        return await host.import_committed_history(ExternalCommittedHistory(
            harness='hermes', session_id=source_session_id, cwd=str(root), history=history))
    finally:
        await host.shutdown()
