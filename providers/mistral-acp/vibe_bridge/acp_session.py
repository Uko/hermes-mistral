"""Minimal ACP transport: agent text is data, never a tool authority."""
import contextlib
import itertools
import json
import queue
import subprocess
import threading
import time
from vibe_bridge.context_handoff import image_content_blocks


class ACPError(RuntimeError):
    pass


class PromptResult(tuple):
    """Keep the existing text/reason pair and retain final ACP usage."""
    def __new__(cls, text, reason, usage, context_tokens=None):
        result = super().__new__(cls, (text, reason))
        result.usage = usage
        result.context_tokens = context_tokens
        return result


class ACPSession:
    def __init__(self, command):
        self._proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True, bufsize=1, errors='replace')
        self._ids = itertools.count(1)
        self._pending = {}
        self._lock = threading.Lock()
        self._usage_ready = threading.Condition(self._lock)
        self._write_lock = threading.Lock()
        self._turn_text = {}
        self._turn_tools = {}
        self._usage_latest = {}
        self._turn_usage = {}
        self._imported = queue.Queue(maxsize=1)
        self._unusable_sessions = set()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        from vibe_bridge.stderr_diagnostics import DiagnosticSink
        self._diagnostics = DiagnosticSink()
        self._stderr_reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_reader.start()

    def _read_stderr(self):
        import logging
        enabled = True
        while line := self._proc.stderr.readline(8192):
            if not enabled:
                continue
            try:
                self._diagnostics.record(line)
            except (OSError, ValueError):
                logging.getLogger(__name__).warning('Bridge stderr diagnostics unavailable')
                enabled = False

    def _send(self, data):
        with self._write_lock:
            try:
                self._proc.stdin.write(json.dumps(data) + '\n')
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise ACPError('ACP process unavailable') from exc

    def _read(self):
        for line in self._proc.stdout:
            try:
                msg = json.loads(line)
            except (ValueError, TypeError):
                continue
            if not isinstance(msg, dict):
                continue
            if 'method' in msg and 'id' in msg:
                # Never grant Vibe its own filesystem, shell, terminal or approval requests.
                with contextlib.suppress(ACPError):
                    self._send({'jsonrpc':'2.0','id':msg['id'],
                                'error':{'code':-32601,'message':'Client operation unavailable'}})
            elif msg.get('method') == 'hermes/context_imported':
                sid = msg.get('params', {}).get('sessionId')
                if isinstance(sid,str) and sid:
                    with contextlib.suppress(queue.Full):
                        self._imported.put_nowait(sid)
            elif msg.get('method') == 'session/update':
                params = msg.get('params', {})
                update = params.get('update', {}) if isinstance(params, dict) else {}
                if not isinstance(update, dict):
                    continue
                content = update.get('content', {})
                with self._lock:
                    sid = params.get('sessionId')
                    if update.get('sessionUpdate') == 'usage_update':
                        meta = update.get('_meta')
                        if isinstance(sid, str) and isinstance(meta, dict):
                            used, size = update.get('used'), update.get('size')
                            prompt, output = meta.get('promptTokens'), meta.get('completionTokens')
                            if all(type(x) is int and x >= 0 for x in (used, size, prompt, output)) and size > 0:
                                sample = (used, prompt, output)
                                self._usage_latest[sid] = sample
                                if sid in self._turn_usage:
                                    self._turn_usage[sid].append(sample)
                                self._usage_ready.notify_all()
                    turn = self._turn_text.get(sid)
                    if turn is not None:
                        if (update.get('sessionUpdate') == 'agent_message_chunk'
                                and isinstance(content, dict) and content.get('type') == 'text'):
                            turn.append(content.get('text', ''))
                        elif update.get('sessionUpdate') in ('tool_call', 'tool_call_update'):
                            self._record_tool_update(self._turn_tools[sid], update)
            elif 'id' in msg:
                with self._lock:
                    target = self._pending.get(msg['id'])
                if target is not None:
                    target.put(msg)
        with self._lock:
            for target in self._pending.values():
                target.put(None)

    @staticmethod
    def _record_tool_update(calls, update):
        # Vibe 3.2.7's effect projection puts its routed name in _meta.
        cid = update.get('toolCallId')
        if not isinstance(cid, str) or not cid:
            calls[None] = 'unknown'
            return
        meta = update.get('_meta')
        meta = meta if isinstance(meta, dict) else {}
        name = meta.get('tool_name')
        if update['sessionUpdate'] == 'tool_call':
            if cid in calls:
                calls[cid] = 'unknown'
                return
            if 'checkpoint_kind' in meta and not name:
                calls[cid] = 'checkpoint'
                return
            if name == 'search_tool_functions':
                calls[cid] = 'discovery'
                return
            if isinstance(name, str) and name.startswith('mcp_hermes.'):
                calls[cid] = 'bridge'
                return
            calls[cid] = 'native'
        elif cid not in calls:
            calls[cid] = 'unknown'
            return
        state = calls[cid]
        if state == 'bridge' and name is not None and (not isinstance(name, str) or not name.startswith('mcp_hermes.')):
            calls[cid] = 'unknown'
            return
        if state == 'checkpoint' and name is not None:
            calls[cid] = 'unknown'
            return
        if state == 'discovery' and name not in (None, 'search_tool_functions'):
            calls[cid] = 'unknown'
            return
        if state in ('bridge', 'checkpoint', 'discovery', 'unknown', 'executed'):
            return
        if name is not None and (not isinstance(name, str) or name.startswith('mcp_hermes.')):
            calls[cid] = 'unknown'
            return
        status = update.get('status')
        if status == 'failed':
            output = update.get('rawOutput')
            error = output.get('error') if isinstance(output, dict) else None
            code = error.get('code') if isinstance(error, dict) else (output.get('code') if isinstance(output, dict) else None)
            calls[cid] = 'denied' if code == 'tool_denied' else 'unknown'
        elif status == 'completed':
            calls[cid] = 'executed'
        elif status not in (None, 'pending', 'in_progress'):
            calls[cid] = 'unknown'
        elif state != 'native':
            calls[cid] = 'unknown'

    def request(self, method, params, *, timeout=45):
        request_id = next(self._ids)
        response = queue.Queue(maxsize=1)
        with self._lock:
            self._pending[request_id] = response
        try:
            self._send({'jsonrpc':'2.0','id':request_id,'method':method,'params':params})
            try:
                reply = response.get(timeout=timeout)
            except queue.Empty as exc:
                raise ACPError('ACP request timed out') from exc
            if reply is None:
                raise ACPError('ACP stream closed')
            if 'error' in reply:
                code = reply['error'].get('code') if isinstance(reply['error'], dict) else None
                raise ACPError(f'ACP request failed ({code})')
            if not isinstance(reply.get('result'), dict):
                raise ACPError('invalid ACP response')
            return reply['result']
        finally:
            with self._lock:
                self._pending.pop(request_id, None)

    def wait_imported_session(self, *, timeout=90):
        try:
            return self._imported.get(timeout=timeout)
        except queue.Empty as exc:
            raise ACPError('context import unavailable') from exc

    def initialize(self):
        return self.request('initialize', {'protocolVersion':1, 'clientCapabilities':{},
                            'clientInfo':{'name':'hermes-bridge-test','version':'0.1'}})

    def open(self, cwd, mcp_servers):
        result = self.request('session/new', {'cwd':cwd, 'mcpServers':mcp_servers}, timeout=90)
        sid = result.get('sessionId')
        if not isinstance(sid, str) or not sid:
            raise ACPError('missing ACP session id')
        return sid

    def load(self, cwd, sid, mcp_servers):
        if not isinstance(sid, str) or not sid:
            raise ACPError('missing ACP session id')
        self.request('session/load', {'cwd':cwd, 'sessionId':sid, 'mcpServers':mcp_servers}, timeout=90)
        return sid

    def select_option(self, sid, config_id, value):
        result = self.request('session/set_config_option', {'sessionId':sid, 'configId':config_id, 'value':value})
        options = result.get('configOptions', [])
        if not any(o.get('id') == config_id and o.get('currentValue') == value for o in options):
            raise ACPError('requested session option was not confirmed')

    def select_model(self, sid, model):
        self.select_option(sid, 'model', model)

    def prompt(self, sid, text, *, timeout=180):
        blocks = image_content_blocks(text)
        with self._lock:
            if sid in self._turn_text:
                raise ACPError('a prompt is already active for this session')
            if sid in self._unusable_sessions:
                raise ACPError('session cannot be reused after an incomplete turn')
            chunks = []
            self._turn_text[sid] = chunks
            self._turn_tools[sid] = {}
            baseline = self._usage_latest.get(sid)
            self._turn_usage[sid] = []
        try:
            result = self.request('session/prompt', {'sessionId':sid, 'prompt':blocks}, timeout=timeout)
            with self._usage_ready:
                if any(state not in ('denied', 'bridge', 'checkpoint', 'discovery')
                       for state in self._turn_tools[sid].values()):
                    raise ACPError('native tool execution or unconfirmed outcome')
                usage = result.get('usage')
                context = None
                if baseline and isinstance(usage, dict):
                    prompt, output = usage.get('inputTokens'), usage.get('outputTokens')
                    if type(prompt) is int and prompt >= 0 and type(output) is int and output >= 0:
                        deadline = time.monotonic() + 1.0
                        while True:
                            matches = [sample for sample in self._turn_usage[sid]
                                       if sample[1] - baseline[1] == prompt and sample[2] - baseline[2] == output]
                            if matches:
                                context = matches[-1][0] or None
                                break
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            self._usage_ready.wait(remaining)
                return PromptResult(''.join(chunks), result.get('stopReason'), usage, context)
        except BaseException:
            # ACP updates carry session IDs, not turn IDs: a late chunk cannot
            # safely be distinguished from a new turn on the same session.
            with self._lock:
                self._unusable_sessions.add(sid)
            raise
        finally:
            with self._lock:
                self._turn_text.pop(sid, None)
                self._turn_tools.pop(sid, None)
                self._turn_usage.pop(sid, None)

    def close(self):
        if self._proc.stdin:
            with contextlib.suppress(OSError):
                self._proc.stdin.close()
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill(); self._proc.wait()
        self._reader.join(timeout=2)
        self._stderr_reader.join(timeout=2)
        if self._proc.stdout:
            self._proc.stdout.close()
        if self._proc.stderr:
            self._proc.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
