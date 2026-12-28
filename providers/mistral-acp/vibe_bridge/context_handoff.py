"""Validate and separate Hermes context without logging, truncating or executing it."""
from dataclasses import dataclass
import copy
import json
import base64
import binascii

from vibe_bridge.history_projection import ProjectionError, project_history


class ContextError(ValueError):
    pass


@dataclass(frozen=True)
class Context:
    system: str
    history: list
    current_user: str | list
    recovery_prompt: str | None = None
    recovered_tool_calls: tuple = ()


def image_content_blocks(content):
    """Convert supported OpenAI user content to ordered ACP blocks, or fail closed."""
    if isinstance(content, str):
        return [{'type': 'text', 'text': content}]
    if not isinstance(content, list) or not content:
        raise ContextError('unsupported user content')
    blocks = []
    for part in content:
        if not isinstance(part, dict):
            raise ContextError('unsupported user content part')
        if part.get('type') == 'text' and set(part) == {'type', 'text'} and isinstance(part['text'], str) and not blocks:
            blocks.append(dict(part))
        elif part.get('type') == 'image_url' and set(part) == {'type', 'image_url'}:
            image = part['image_url']
            if not isinstance(image, dict) or set(image) != {'url'} or not isinstance(image['url'], str):
                raise ContextError('unsupported image URL')
            prefix, sep, data = image['url'].partition(';base64,')
            if not sep or prefix not in {'data:image/png', 'data:image/jpeg', 'data:image/gif', 'data:image/webp'} or not data:
                raise ContextError('unsupported image URL')
            try:
                base64.b64decode(data, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ContextError('invalid image data') from exc
            blocks.append({'type': 'image', 'mimeType': prefix[5:], 'data': data})
        else:
            raise ContextError('unsupported or reordered user content part')
    return blocks


class ContextFiles:
    """Private, disposable staging; keep alive while bind mounts are in use."""
    def __init__(self, context, *, scratch=None):
        self._scratch = scratch
        if not isinstance(context, Context):
            raise ContextError('validated context required')
        self.context = copy.deepcopy(context)
        self._directory = None

    def __enter__(self):
        import os
        import tempfile
        from pathlib import Path
        self._directory = tempfile.TemporaryDirectory(prefix='vibe-context-', dir=self._scratch)
        root = Path(self._directory.name)
        self.system_path, self.history_path = str(root/'system'), str(root/'history.json')
        try:
            for path, text in ((self.system_path,self.context.system),
                               (self.history_path,json.dumps(self.context.history,ensure_ascii=False))):
                fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
                with os.fdopen(fd,'w',encoding='utf-8') as out:
                    out.write(text)
        except BaseException:
            self._directory.cleanup()
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        self._directory.cleanup()


class BoundContext:
    """One-turn guard; caller must first import and select this exact context.

    This compares the handoff snapshot and session. It cannot itself prove that
    provisioning occurred; the caller owns that obligation.
    """
    def __init__(self, context, session, sid):
        if not isinstance(context, Context) or not isinstance(sid, str) or not sid:
            raise ContextError('invalid context binding')
        self._context = copy.deepcopy(context)
        self._session = session
        self._sid = sid
        self._used = False

    def __call__(self, session, sid, messages):
        if self._used or session is not self._session or sid != self._sid:
            return False
        try:
            matches = prepare_context(messages) == self._context
        except ContextError:
            return False
        if matches:
            self._used = True
        return matches


def prepare_context(messages):
    if isinstance(messages, list) and messages and isinstance(messages[-1], dict) \
            and messages[-1].get('role') == 'tool':
        from vibe_bridge.recovery import prepare_recovery
        recovery = prepare_recovery(messages)
        return recovery.context
    if not isinstance(messages, list) or len(messages) < 2:
        raise ContextError('expected system and user messages')
    if not all(isinstance(m, dict) for m in messages):
        raise ContextError('invalid message')
    first, last = messages[0], messages[-1]
    if set(first) != {'role','content'} or set(last) != {'role','content'}:
        raise ContextError('unsupported system or current user metadata')
    if first.get('role') != 'system' or not isinstance(first.get('content'), str) or not first['content']:
        raise ContextError('nonempty leading system message required')
    if last.get('role') != 'user':
        raise ContextError('final user message required')
    image_content_blocks(last.get('content'))
    history = messages[1:-1]
    for message in history:
        role, content = message.get('role'), message.get('content')
        if role not in {'user','assistant','tool'}:
            raise ContextError('unsupported history role')
        if role == 'user':
            image_content_blocks(content)
    try:
        history = project_history(history)
    except ProjectionError as exc:
        raise ContextError(str(exc)) from exc
    for message in history:
        if message['role'] == 'user':
            image_content_blocks(message['content'])
    try:
        json.dumps(history, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise ContextError('history not serializable') from exc
    return Context(first['content'], copy.deepcopy(history), copy.deepcopy(last['content']))
