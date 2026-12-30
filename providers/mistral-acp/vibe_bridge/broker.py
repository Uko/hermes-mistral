"""In-process structured call broker. Not a transport or a security sandbox."""
from dataclasses import dataclass, field
import copy
import json
import logging
import queue
import secrets
import threading
import time


# Only a local retirement verdict, never derived from MCP cancellation text.
FALLBACK_ONLY = object()


class DetachedWait(Exception):
    """The peer stopped waiting, but Hermes still owns this call."""


class BridgeError(RuntimeError):
    pass


@dataclass(frozen=True)
class Call:
    id: str
    name: str
    arguments: dict
    before_first_result: bool = True


@dataclass
class _Pending:
    call: Call
    done: threading.Event = field(default_factory=threading.Event)
    result: object = None
    error: str | None = None
    on_cancel: object = None
    registered: float = field(default_factory=time.monotonic)
    retire_wait: object = None
    recoverable: bool = False
    fallback_only: bool = False


SKILL_READER = 'acp_read_skill_result'
PAGE_LIMIT = 8192


class Bridge:
    def __init__(self, allowed_tools, *, native_names=(), advertised=()):
        from vibe_bridge.tool_identity import catalogue
        self._failed_tool = None
        self._allowed = frozenset(allowed_tools)
        self._page_skills = ('skill_view' in self._allowed and SKILL_READER in advertised
                             and SKILL_READER not in self._allowed)
        self._skill_result = None
        self._known_tools = catalogue(native_names, advertised or self._allowed) | self._allowed
        self._lock = threading.Lock()
        self._queue = queue.Queue()
        self._pending = {}
        self._requests = {}
        self._cancelled_before_registration = set()
        self._cancellation_overflow = False
        self._interrupted = False
        self._closed = False
        self._has_result = False
        self._detached = None

    def call(self, name, arguments, *, timeout, session=None, request_id=None):
        local_read = self._page_skills and name == SKILL_READER
        if (not local_read and name not in self._allowed) or not isinstance(arguments, dict) or timeout <= 0:
            raise BridgeError('tool not allowed or invalid arguments')
        if session is not None and (not isinstance(session, str) or type(request_id) not in (str, int)):
            raise BridgeError('invalid request identity')
        key = (session, type(request_id), request_id) if session is not None else None
        arguments = copy.deepcopy(arguments)
        with self._lock:
            # Parallel requests queued before progress are still immediate replays.
            item = _Pending(Call(secrets.token_hex(16), name, arguments, not self._has_result))
            if self._closed:
                raise BridgeError('bridge closed')
            if self._cancellation_overflow:
                raise BridgeError('bridge cancellation capacity exhausted')
            if key is not None and key in self._cancelled_before_registration:
                self._cancelled_before_registration.remove(key)
                raise BridgeError('tool call cancelled')
            if key is not None and key in self._requests:
                raise BridgeError('duplicate request id')
            if local_read:
                return self._read_skill_locked(session, arguments)
            if key is not None:
                self._requests[key] = item.call.id
            self._pending[item.call.id] = item
            self._queue.put(item)
        try:
            if not item.done.wait(timeout):
                with self._lock:
                    expired = self._pending.pop(item.call.id, None)
                    if expired is not None:
                        self._interrupted = True
                if expired is not None:
                    try:
                        if expired.on_cancel is not None:
                            expired.on_cancel()
                    finally:
                        raise BridgeError('tool call timed out')
            if item.error:
                raise BridgeError(item.error)
            value = item.result
            # Hermes intentionally exempts skill_view from both result budgets.
            # Keep one reference to the already delivered text, never a file path.
            if (self._page_skills and name == 'skill_view' and session and isinstance(value, str)
                    and len(value) >= 1024 * 1024
                    and (len(value) >= 8 * 1024 * 1024
                         or len(json.dumps(value, ensure_ascii=False).encode()) >= 8 * 1024 * 1024)):
                with self._lock:
                    if self._closed or self._interrupted:
                        raise BridgeError('bridge closed')
                    result_id = secrets.token_hex(16)
                    self._skill_result = (result_id, value)
                return {'result_id': result_id, 'characters': len(value), 'reader': SKILL_READER,
                        'instructions': 'Skill loaded. Read by zero-based character offset, '
                                        'up to 8192 characters per page. Do not repeat skill_view.',
                        'preview': value[:512]}
            return value
        finally:
            with self._lock:
                if key is not None and self._requests.get(key) == item.call.id:
                    del self._requests[key]

    def _read_skill_locked(self, session, args):
        if (self._interrupted or self._skill_result is None
                or set(args) != {'result_id', 'offset', 'limit'}):
            raise BridgeError('invalid page')
        # MCP sessions rotate. The authenticated server and broker are turn-local.
        result_id, value = self._skill_result
        start, count = args['offset'], args['limit']
        if (not session or args['result_id'] != result_id
                or type(start) is not int or not 0 <= start < len(value)
                or type(count) is not int or not 1 <= count <= PAGE_LIMIT):
            raise BridgeError('invalid page')
        return {'text': value[start:start + count], 'offset': start, 'characters': len(value)}

    def reject_unregistered(self, name):
        from vibe_bridge.tool_identity import tool_label
        if isinstance(name, str) and name and name not in self._known_tools:
            with self._lock:
                if not self._closed:
                    self._failed_tool = tool_label(name)
                    self._close_locked()

    @property
    def failed_tool(self):
        with self._lock:
            return self._failed_tool

    def seal_if_idle(self):
        """Atomically block late calls before handing control to another provider."""
        with self._lock:
            if self._closed or self._pending or self._interrupted:
                return False
            self._skill_result = None
            self._closed = True
            return True

    def cancel_call(self, call_id):
        """Host cancellation also revokes a peer-detached handoff."""
        with self._lock:
            self._interrupted = True
            item = self._pending.pop(call_id, None)
            if item is None:
                item = self._detached
                if item is None or item.call.id != call_id:
                    return False
                self._detached = None
            item.error = 'tool call cancelled'
            item.done.set()
            callback = item.on_cancel
        if callback is not None:
            callback()
        return True

    def cancel(self, session, request_id, *, reason=None):
        if not isinstance(session, str) or type(request_id) not in (str, int):
            return False
        key = (session, type(request_id), request_id)
        with self._lock:
            self._interrupted = True
            call_id = self._requests.get(key)
            if call_id is None:
                if len(self._cancelled_before_registration) >= 4096 and key not in self._cancelled_before_registration:
                    # Never discard a cancellation and then permit its request.
                    self._cancellation_overflow = True
                else:
                    self._cancelled_before_registration.add(key)
                return False
            item = self._pending.pop(call_id, None)
            if item is None:
                return False
            item.error = 'tool call cancelled'
            callback = item.on_cancel
            # This entry point handles a peer withdrawing its MCP request.
            # Binding the owner at handoff, not peer text or elapsed time,
            # determines whether the host operation can outlive the peer.
            if (item.on_cancel is not None and item.retire_wait is not None
                    and not self._closed
                    and not any(other.on_cancel is not None for other in self._pending.values())):
                # One host handoff per driver. Seal and wake undispatched siblings
                # before releasing the lock, including a dequeued but unbound call.
                self._close_locked()
                self._detached = item
                cancelled_at = time.monotonic()
                retire = item.retire_wait
            else:
                retire = None
                item.done.set()
        if retire is not None:
            try:
                verdict = retire()
            except Exception:
                verdict = False
            with self._lock:
                if self._detached is not item:
                    return True  # host shutdown already won
                item.recoverable = verdict is True
                item.fallback_only = verdict is FALLBACK_ONLY
                item.done.set()
            if item.recoverable:
                logging.getLogger('vibe_bridge.acp_session').info(
                    'ACP peer_wait=detached elapsed_ms=%d',
                    round((cancelled_at - item.registered) * 1000))
            else:
                logging.getLogger('vibe_bridge.acp_session').warning(
                    'ACP peer_wait=%s elapsed_ms=%d',
                    'fallback_pending' if item.fallback_only else 'uncertain',
                    round((cancelled_at - item.registered) * 1000))
            return True
        if callback is not None and item.retire_wait is None:
            callback()
        return True

    def on_cancel(self, call_id, callback, *, retire_wait=None):
        if not callable(callback):
            raise ValueError('cancel callback must be callable')
        with self._lock:
            item = self._pending.get(call_id)
            if item is None:
                return False
            if item.on_cancel is not None:
                raise BridgeError('cancel callback already bound')
            item.on_cancel = callback
            item.retire_wait = retire_wait
            return True

    def is_pending(self, call_id):
        """Snapshot only: cancellation can race with subsequent host execution."""
        with self._lock:
            return call_id in self._pending

    def next_call(self, *, timeout):
        deadline = time.monotonic() + timeout
        while True:
            try:
                item = self._queue.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty as exc:
                raise BridgeError('no call available') from exc
            with self._lock:
                if item.call.id in self._pending:
                    return item.call

    def resolve(self, call_id, result):
        with self._lock:
            item = self._pending.pop(call_id, None)
            if item is not None:
                item.result = result
                self._has_result = True
                item.done.set()
                return
            detached = self._detached
            if detached is None or detached.call.id != call_id:
                raise BridgeError('unknown or expired call')
        # Do not consume the handoff until peer retirement is confirmed.
        # A concurrent host cancellation must still be able to revoke it.
        ready = detached.done.wait(30)
        with self._lock:
            if self._detached is detached:
                self._detached = None
                if ready and detached.recoverable:
                    raise DetachedWait()
                if ready and detached.fallback_only:
                    raise DetachedWait(FALLBACK_ONLY)
        raise BridgeError('unconfirmed tool cancellation')

    def seal_for_summary(self, call_id):
        """Retire the final handoff without releasing another tool-loop step."""
        with self._lock:
            item = self._pending.get(call_id)
            if item is not None and item.on_cancel is not None and not self._closed:
                self._close_locked()
                return True
            detached = self._detached
            if detached is None or detached.call.id != call_id:
                return False
        # A peer withdrawal is safe only after confirmed retirement. A host
        # stop can still revoke the handoff while we wait.
        ready = detached.done.wait(30)
        with self._lock:
            if self._detached is not detached or not ready or not detached.recoverable:
                return False
            self._close_locked()
            return True

    def reject_replay(self, call_id):
        """Seal before fallback only if all remaining calls are undispatched."""
        with self._lock:
            if (self._closed or self._interrupted or call_id not in self._pending
                    or any(item.on_cancel is not None for item in self._pending.values())):
                return False
            self._close_locked()
            return True

    def _close_locked(self):
        self._skill_result = None
        self._closed = True
        if self._detached is not None:
            self._detached.done.set()
            self._detached = None
        for item in self._pending.values():
            item.error = 'bridge closed'
            item.done.set()
        self._pending.clear()
        self._cancelled_before_registration.clear()

    def close(self):
        with self._lock:
            self._close_locked()
