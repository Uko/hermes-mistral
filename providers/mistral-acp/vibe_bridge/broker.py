"""In-process structured call broker. Not a transport or a security sandbox."""
from dataclasses import dataclass, field
import copy
import queue
import secrets
import threading
import time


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


class Bridge:
    def __init__(self, allowed_tools):
        self._allowed = frozenset(allowed_tools)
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
        if name not in self._allowed or not isinstance(arguments, dict) or timeout <= 0:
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
            return item.result
        finally:
            with self._lock:
                if key is not None and self._requests.get(key) == item.call.id:
                    del self._requests[key]

    def seal_if_idle(self):
        """Atomically block late calls before handing control to another provider."""
        with self._lock:
            if self._closed or self._pending or self._interrupted:
                return False
            self._closed = True
            return True

    def cancel_call(self, call_id):
        with self._lock:
            self._interrupted = True
            item = self._pending.pop(call_id, None)
            if item is None:
                return False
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
            # Vibe 3.2.7 reports the outer cap as generic caller cancellation. Only a
            # dispatched request near the nested-call cap can retire its peer.
            # Never apply this to host cancellation, close or broker expiry.
            elapsed = time.monotonic() - item.registered
            if (reason in ('caller cancelled', 'timed out after 60.0s', 'timed out after 60s')
                    and item.retire_wait is not None and 58 <= elapsed <= 62
                    and not self._closed and not self._pending):
                self._closed = True
                self._detached = item
                retire = item.retire_wait
            else:
                retire = None
                item.done.set()
        if retire is not None:
            try:
                item.recoverable = retire() is True
                if item.recoverable:
                    return True
            except Exception:
                # Unconfirmed teardown must still interrupt the owner.
                item.recoverable = False
            finally:
                item.done.set()
        if callback is not None:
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
            self._detached = None
        if detached.done.wait(30) and detached.recoverable:
            raise DetachedWait()
        raise BridgeError('unconfirmed tool cancellation')

    def reject_replay(self, call_id):
        """Seal before fallback only if all remaining calls are undispatched."""
        with self._lock:
            if (self._closed or self._interrupted or call_id not in self._pending
                    or any(item.on_cancel is not None for item in self._pending.values())):
                return False
            self._close_locked()
            return True

    def _close_locked(self):
        self._closed = True
        for item in self._pending.values():
            item.error = 'bridge closed'
            item.done.set()
        self._pending.clear()
        self._cancelled_before_registration.clear()

    def close(self):
        with self._lock:
            self._close_locked()
