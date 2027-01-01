"""Minimal ACP transport: agent text is data, never a tool authority."""
import contextlib
import itertools
import logging
import json
import os
import signal
from vibe_bridge.prompt_trace import PromptTrace, failure_site
import queue
from vibe_bridge.tool_identity import catalogue, tool_label
import subprocess
import threading
import time
from vibe_bridge.context_handoff import image_content_blocks


_LOG = logging.getLogger(__name__)
_level = os.environ.get('MISTRAL_ACP_LOG_LEVEL', '').strip().upper()
if _level in ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'):
    _LOG.setLevel(_level)

_SAFE_STATES = ('slept', 'denied', 'bridge', 'checkpoint', 'discovery', 'preflight_refused', 'not_started', 'read_failed', 'bare_failed', 'denial_echo')
_READS = {'skill_pending': ('skill', 'skill'), 'file_pending': ('read_file', 'file_read')}


class ReconciledFailure(RuntimeError):
    """Terminal response; still requires broker and history checks."""


class ACPError(RuntimeError):
    pass


class RPCFailure(ACPError):
    def __init__(self, code):
        self.code = code if type(code) is int and -(2**31) <= code < 2**31 else None
        self.outcome = 'unconfirmed'
        super().__init__(f'ACP request failed ({self.code})')


class ACPTransportError(ACPError):
    """Disconnected or stalled peer. Only safe to retry before prompting."""


class PromptRejected(ACPError):
    pass


class PromptCancelled(ACPError):
    pass


class PromptResult(tuple):
    """Keep the existing text/reason pair and retain final ACP usage."""
    def __new__(cls, text, reason, usage, context_tokens=None):
        result = super().__new__(cls, (text, reason))
        result.usage = usage
        result.context_tokens = context_tokens
        return result


class ACPSession:
    def __init__(self, command, *, native_names=(), tools=()):
        strict = os.environ.get('MISTRAL_ACP_STRICT', 'false').strip().lower()
        if strict not in ('true', 'false'):
            raise ValueError('MISTRAL_ACP_STRICT must be true or false')
        self.strict = strict == 'true'
        self._traces = {}
        self._native_names = frozenset(native_names)
        self._bridge_names = frozenset(tools)
        self._known_tools = catalogue(self._native_names, self._bridge_names)
        self._unregistered = {}
        self._failed_tool = {}
        self._spawned = time.monotonic()
        self.timings = {}
        self._prompt_times = {}
        self._closed = False
        # Allow the Docker runner its full six-second EOF grace and TERM window.
        self._exit_grace = 9 if command[:2] in (['docker', 'run'], ['docker', 'exec']) else 5
        self._proc = subprocess.Popen(command, start_new_session=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True, bufsize=1, errors='replace')
        self._ids = itertools.count(1)
        self._pending = {}
        self._prompt_ids = {}
        self._lock = threading.Lock()
        self._usage_ready = threading.Condition(self._lock)
        self._write_lock = threading.Lock()
        self._turn_text = {}
        self._turn_tools = {}
        self._sleeps = {}
        self._tool_details = {}
        self._usage_latest = {}
        self._turn_usage = {}
        self._imported = queue.Queue(maxsize=1)
        self._unusable_sessions = set()
        self._thinking_levels = {}
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        from vibe_bridge.stderr_diagnostics import DiagnosticSink
        self._diagnostics = DiagnosticSink()
        self._stderr_reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_reader.start()

    def _read_stderr(self):
        enabled = True
        while line := self._proc.stderr.readline(8192):
            if not enabled:
                continue
            try:
                self._diagnostics.record(line)
            except (OSError, ValueError):
                logging.getLogger(__name__).warning('Bridge stderr diagnostics unavailable')
                enabled = False
        if enabled:
            with contextlib.suppress(OSError, ValueError):
                self._diagnostics.finish()

    def _send(self, data):
        with self._write_lock:
            if self._proc.stdin.closed:
                raise ACPTransportError('ACP process unavailable')
            if data.get('method') == 'session/prompt':
                with self._lock:
                    self._prompt_ids[data['id']] = data['params']['sessionId']
            try:
                self._proc.stdin.write(json.dumps(data) + '\n')
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise ACPTransportError('ACP process unavailable') from exc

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
                    if msg['method'] == 'session/request_permission':
                        params = msg.get('params')
                        if isinstance(params, dict) and isinstance(params.get('sessionId'), str):
                            call = params.get('toolCall')
                            call = call if isinstance(call, dict) else {}
                            cid = call.get('toolCallId')
                            with self._lock:
                                trace = self._traces.get(params['sessionId'])
                                if trace:
                                    trace.record(cid if isinstance(cid, str) and cid else None,
                                                 call, 'permission_refused')
            elif msg.get('method') == 'hermes/context_imported':
                sid = msg.get('params', {}).get('sessionId')
                if isinstance(sid,str) and sid:
                    for key in ('preload_ms', 'idle_ms'):
                        value = msg['params'].get(key)
                        if type(value) is int and 0 <= value <= 86400000:
                            self.timings[key] = value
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
                            if content.get('text') and sid in self._prompt_times:
                                self._prompt_times[sid].setdefault('first', time.monotonic())
                            turn.append(content.get('text', ''))
                        elif update.get('sessionUpdate') in ('tool_call', 'tool_call_update'):
                            calls = self._turn_tools[sid]
                            cid = update.get('toolCallId')
                            if not isinstance(cid, str) or not cid:
                                cid = None
                            before = calls.get(cid)
                            self._record_effect(calls, update, self._sleeps[sid])
                            self._check_registration(sid, cid, update, calls)
                            self._describe_update(self._tool_details[sid], cid, before, calls[cid], update)
                            status = update.get('status')
                            if status not in ('completed', 'failed', 'pending', 'in_progress'):
                                status = 'missing' if status is None else 'other'
                            if self._traces[sid]:
                                self._traces[sid].record(cid, update,
                                    f"{update['sessionUpdate']} {status} {before or 'new'}>{calls[cid]}")
            elif 'id' in msg:
                with self._lock:
                    self._prompt_ids.pop(msg['id'], None)
                    target = self._pending.get(msg['id'])
                if target is not None:
                    target.put(msg)
        with contextlib.suppress(queue.Full):
            self._imported.put_nowait(None)
        with self._lock:
            for target in self._pending.values():
                with contextlib.suppress(queue.Full):
                    target.put_nowait(None)

    def _describe_update(self, details, cid, before, after, update):
        # The monitor alone decides admission. Record only catalogue or fixed labels, never
        # arbitrary tool names, call IDs, arguments, output or peer errors.
        if before in ('executed', 'unknown') and cid in details:
            return
        meta = update.get('_meta')
        name = meta.get('tool_name') if isinstance(meta, dict) else None
        if isinstance(name, str) and name.startswith('mcp_hermes.'):
            tool = 'bridge'
        elif isinstance(name, str) and name in self._native_names:
            tool = tool_label(name)
        elif name in ('file', 'edit', 'read', 'write', 'read_file', 'write_file', 'bash',
                      'run_typescript', 'skill', 'search_tool_functions',
                      'grep', 'glob', 'edit_file', 'list_files', 'search_replace'):
            tool = name
        else:
            tool = 'missing' if name is None else 'other'
        previous = details.get(cid)
        if previous and previous[0] != 'missing':
            tool = previous[0]
        status = update.get('status')
        if status not in ('completed', 'failed', 'pending', 'in_progress'):
            status = 'missing' if status is None else 'other'
        if cid is None:
            reason = 'missing_id'
        elif before is not None and update['sessionUpdate'] == 'tool_call':
            reason = 'duplicate_start'
        elif before is None and update['sessionUpdate'] == 'tool_call_update':
            reason = 'orphan_update'
        elif after == 'executed':
            reason = 'executed'
        elif after in ('native', 'sleep_pending') or after in _READS:
            reason = 'unfinished'
        elif before in ('bridge', 'discovery', 'checkpoint'):
            reason = 'identity_conflict'
        elif before == 'denied' and status == 'failed' and update.get('rawOutput') is None:
            reason = 'denial_then_failed_without_output'
        elif status == 'failed':
            reason = 'unconfirmed_failure'
        else:
            reason = 'unclassified'
        saw_denial = after == 'denied' or (previous is not None and previous[3])
        details[cid] = (tool, status, reason, saw_denial)

    def _unsafe_summary(self, sid):
        calls = self._turn_tools[sid]
        counts = {state: 0 for state in ('executed', 'native', 'unknown')}
        examples = []
        denials = sum(detail[3] for detail in self._tool_details[sid].values())
        for cid, state in calls.items():
            if state in _READS or state == 'sleep_pending':
                state = 'native'
            if state in counts:
                counts[state] += 1
                if counts[state] == 1:
                    tool, status, reason, _ = self._tool_details[sid][cid]
                    examples.append(f'state={state} tool={tool} status={status} reason={reason}')
        return f'counts={counts} denials_seen={denials} ' + '; '.join(examples)

    def failed_tool(self, sid):
        with self._lock:
            return self._failed_tool.get(sid)

    def _check_registration(self, sid, cid, update, calls):
        # An update can omit the opening name. Never echo arbitrary peer text,
        # arguments or error payloads in a host error, logs or Discord.
        meta = update.get('_meta')
        name = meta.get('tool_name') if isinstance(meta, dict) else None
        if not self._native_names:
            return  # Without discovery, absence is not evidence of an unknown name.
        names = self._unregistered[sid]
        if isinstance(name, str) and name and name not in self._known_tools:
            label = tool_label(name)
            if cid is not None:
                names.setdefault(cid, label)
        else:
            label = names.get(cid)
        if label and update.get('status') == 'completed':
            _LOG.warning('ACP unregistered completion tool=%s', label)
        if label and update.get('status') == 'failed':
            self._failed_tool.setdefault(sid, label)
            calls[cid] = 'unknown'

    def _record_effect(self, calls, update, sleeps):
        cid = update.get('toolCallId')
        if not isinstance(cid, str) or not cid:
            return self._record_tool_update(calls, update)
        meta = update.get('_meta')
        name = meta.get('tool_name') if isinstance(meta, dict) else None
        # Only the stock qualified pause has a bounded, side-effect-free receipt.
        # Match the same prompt and call; neither the title nor elapsed time is evidence.
        pause = (name == 'self.sleep' and name in self._native_names
                 and meta == {'tool_name': 'self.sleep', 'effect_kind': 'tool'})
        if calls.get(cid) in ('sleep_pending', 'slept'):
            expected = sleeps.pop(cid, None)
            out = update.get('rawOutput')
            result = out.get('structured_content') if isinstance(out, dict) else None
            seconds = result.get('seconds') if isinstance(result, dict) else None
            if (pause and expected is not None and type(seconds) in (int, float)
                    and seconds == expected and update['sessionUpdate'] == 'tool_call_update'
                    and update.get('status') == 'completed' and 'rawInput' not in update
                    and out == {'type': 'success', 'content': [], 'structured_content': {'seconds': expected}}):
                calls[cid] = 'slept'
            else:
                calls[cid] = 'unknown'
            return
        if cid not in calls and update['sessionUpdate'] == 'tool_call':
            if pause and update.get('status') == 'in_progress':
                args = update.get('rawInput')
                seconds = args.get('seconds') if isinstance(args, dict) else None
                if (type(seconds) in (int, float) and 0 < seconds <= 30
                        and len(args) == 1 and 'rawOutput' not in update):
                    sleeps[cid] = seconds
                    calls[cid] = 'sleep_pending'
                    return
        self._record_tool_update(calls, update)

    def _record_tool_update(self, calls, update):
        # Vibe 3.2.9's effect projection puts its routed name in _meta.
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
            for pending, (tool, effect) in _READS.items():
                if name == tool and meta.get('effect_kind') == effect and tool in self._native_names:
                    calls[cid] = pending
        elif cid not in calls:
            calls[cid] = 'unknown'
            return
        state = calls[cid]
        if (state == 'denied' and update.get('status') == 'failed' and not meta
                and update.get('rawOutput') is None and update.get('rawInput') is None):
            calls[cid] = 'denial_echo'
            return
        if state in ('preflight_refused', 'not_started', 'read_failed', 'bare_failed', 'denial_echo') or (state in _READS and (
                name not in (None, _READS[state][0]) or meta.get('effect_kind') not in (None, _READS[state][1]))):
            calls[cid] = 'unknown'
            return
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
            # Stock 3.2.9 SkillReadHandler exits before read_materialized_skill.
            if (state == 'skill_pending' and code in ('unknown_skill', 'invalid_arguments')
                    and ('error' not in output or (isinstance(error, dict) and 'code' not in output))):
                calls[cid] = 'not_started'
            elif (state == 'native' and update['sessionUpdate'] == 'tool_call'
                  and isinstance(name, str) and name in self._native_names
                  and 'checkpoint_kind' not in meta and isinstance(error, dict)
                  and 'code' not in output and isinstance(code, str) and code.strip()
                  and code != 'tool_denied' and name == 'web_search'
                  and meta.get('effect_kind') == 'web_search'):
                # Terminal read-only search failure, not an in-flight update.
                calls[cid] = 'read_failed'
            elif (state == 'native' and update['sessionUpdate'] == 'tool_call'
                  and isinstance(name, str) and name in self._native_names
                  and 'checkpoint_kind' not in meta and isinstance(error, dict)
                  and '.' not in name and name not in self._bridge_names
                  and 'code' not in output and code in ('invalid_tool_call', 'capability_unavailable')):
                # Stock harness refused the initial request, not an execution update.
                calls[cid] = 'preflight_refused'
            elif (state == 'native' and update['sessionUpdate'] == 'tool_call'
                  and meta.get('effect_kind') == 'tool' and 'checkpoint_kind' not in meta
                  and self._native_names and name in self._bridge_names
                  and all(name.lower() != tool.lower() for tool in self._native_names)
                  and not name.lower().startswith('hermes_')
                  and isinstance(error, dict) and 'code' not in output
                  and isinstance(code, str) and code.strip() and code != 'tool_denied'):
                # Only hermes_<name> is enabled through MCP. A single failed
                # bare lookup is not a dispatch. Never infer this from an
                # update to an in-flight call or from an error code alone.
                calls[cid] = 'bare_failed'
            elif (state in _READS and isinstance(code, str) and code and code != 'tool_denied'
                  and ('error' not in output or (isinstance(error, dict) and 'code' not in output))):
                # A terminal failed lookup cannot have outstanding writes. Never
                # generalise to shell, edits, missing identity or incomplete calls.
                calls[cid] = 'read_failed'
            else:
                calls[cid] = 'denied' if code == 'tool_denied' else 'unknown'
        elif status == 'completed':
            calls[cid] = 'executed'
        elif status not in (None, 'pending', 'in_progress'):
            calls[cid] = 'unknown'
        elif state != 'native' and state not in _READS:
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
                raise ACPTransportError('ACP request timed out') from exc
            if reply is None:
                if self._closed:
                    raise PromptCancelled('ACP session closed')
                raise ACPTransportError('ACP stream closed')
            if 'error' in reply:
                code = reply['error'].get('code') if isinstance(reply['error'], dict) else None
                if (reply.get('jsonrpc') != '2.0' or type(reply.get('id')) is not int
                        or 'result' in reply or not isinstance(reply['error'], dict)
                        or not isinstance(reply['error'].get('message'), str)):
                    raise ACPError('invalid ACP response')
                raise RPCFailure(code)
            if not isinstance(reply.get('result'), dict):
                raise ACPError('invalid ACP response')
            return reply['result']
        finally:
            with self._lock:
                self._prompt_ids.pop(request_id, None)
                self._pending.pop(request_id, None)

    def wait_imported_session(self, *, timeout=90):
        try:
            sid = self._imported.get(timeout=timeout)
            if sid is None:
                raise ACPError('context import unavailable')
            return sid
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
        if not isinstance(options, list) or not all(isinstance(o, dict) for o in options):
            raise ACPError('invalid session options')
        confirmed = [o.get('currentValue') for o in options if o.get('id') == config_id]
        # Stock Vibe 3.2.9 returns the canonical ID for this exact alias.
        nano_alias = (config_id == 'model' and value == 'mistral-5-nano'
                      and confirmed == ['mistral-5-0-nano'])
        if confirmed != [value] and not nano_alias:
            raise ACPError('requested session option was not confirmed')
        # Model selection invalidates any previous model's capabilities. Some
        # peers return just the changed option on subsequent mode switches.
        thinking = [o for o in options if o.get('id') == 'thinking']
        if config_id == 'model':
            self._thinking_levels.pop(sid, None)
        if thinking and config_id != 'thinking':
            levels = thinking[0].get('options')
            if len(thinking) != 1 or not isinstance(levels, list):
                raise ACPError('invalid thinking options')
            self._thinking_levels[sid] = {item['value'] for item in levels
                if isinstance(item, dict) and isinstance(item.get('value'), str)
                and not item.get('disabled')}

    def select_thinking(self, sid, effort, *, fallback=()):
        levels = self._thinking_levels.get(sid, fallback)
        ladder = ('low', 'medium', 'high', 'max')
        if effort not in ladder:
            raise ACPError('unknown reasoning effort')
        for level in reversed(ladder[:ladder.index(effort) + 1]):
            if level in levels:
                self.select_option(sid, 'thinking', level)
                return
        raise ACPError('no supported thinking level at or below requested effort')

    def select_model(self, sid, model):
        self.select_option(sid, 'model', model)

    def prompt(self, sid, text, *, timeout=180):
        blocks = image_content_blocks(text)
        # Inspect only the current prompt, never rewrite it or scan history.
        prefix = ''.join(b['text'] for b in blocks if b['type'] == 'text').lstrip()
        if prefix.startswith('/') or (prefix.startswith('$') and len(prefix) > 1
                                      and (prefix[1].isalpha() or prefix[1] == '_')):
            raise PromptRejected('Vibe command and skill prompts are not allowed')
        with self._lock:
            if sid in self._turn_text:
                raise ACPError('a prompt is already active for this session')
            if sid in self._unusable_sessions:
                raise ACPError('session cannot be reused after an incomplete turn')
            chunks = []
            self._turn_text[sid] = chunks
            self._prompt_times[sid] = {'start': time.monotonic()}
            self._turn_tools[sid] = {}
            self._sleeps[sid] = {}
            self._unregistered[sid] = {}
            self._failed_tool.pop(sid, None)
            self._tool_details[sid] = {}
            self._traces[sid] = (PromptTrace(self._prompt_times[sid]['start'],
                                             self._native_names, self._bridge_names)
                                 if _LOG.isEnabledFor(logging.DEBUG) else None)
            baseline = self._usage_latest.get(sid)
            self._turn_usage[sid] = []
        diagnostic = failure = None
        try:
            result = self.request('session/prompt', {'sessionId':sid, 'prompt':blocks}, timeout=timeout)
            with self._usage_ready:
                if sid in self._unusable_sessions or result.get('stopReason') == 'cancelled':
                    raise PromptCancelled('ACP prompt cancelled')
                if any(state not in _SAFE_STATES
                       for state in self._turn_tools[sid].values()):
                    diagnostic = self._unsafe_summary(sid)
                    raise ACPError('native tool execution or unconfirmed outcome')
                states = self._turn_tools[sid].values()
                if self.strict and 'denial_echo' in states:
                    raise ReconciledFailure('strict_denial_echo')
                if result.get('stopReason') in ('max_tokens', 'max_turn_requests'):
                    raise ReconciledFailure('incomplete_stop')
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
                answer = ''.join(chunks)
                if result.get('stopReason') != 'end_turn' or not answer.strip():
                    failure = 'incomplete_stop' if result.get('stopReason') != 'end_turn' else 'empty_response'
                    site = 'acp_session:prompt'
                elif 'denial_echo' in states:
                    failure, site = 'denial_echo_recovered', 'acp_session:prompt'
                elif 'bare_failed' in states or 'read_failed' in states or 'preflight_refused' in states:
                    # Expected routing and read-only misses are diagnostic in both modes.
                    failure, site = 'lookup_recovered', 'acp_session:prompt'
                elif not self.strict and 'not_started' in states:
                    failure, site = 'skill_preflight_recovered', 'acp_session:prompt'
                elif not self.strict and 'denied' in states:
                    failure, site = 'denial_recovered', 'acp_session:prompt'
                return PromptResult(answer, result.get('stopReason'), usage, context)
        except BaseException as exc:
            # ACP updates carry session IDs, not turn IDs: a late chunk cannot
            # safely be distinguished from a new turn on the same session.
            with self._lock:
                if isinstance(exc, RPCFailure):
                    if self._closed or sid in self._unusable_sessions:
                        exc.outcome = 'cancelled'
                    elif any(state not in _SAFE_STATES
                             for state in self._turn_tools[sid].values()):
                        diagnostic = self._unsafe_summary(sid)
                        exc.outcome = 'unsafe_tool'
                    else:
                        exc.outcome = 'clean'
                self._unusable_sessions.add(sid)
                if isinstance(exc, RPCFailure):
                    failure = f'RPCFailure:{exc.code}:{exc.outcome}'
                elif isinstance(exc, ReconciledFailure):
                    failure = exc.args[0]
                else:
                    failure = next((cls.__name__ for cls in (PromptCancelled, ACPTransportError,
                                   ACPError, TimeoutError, OSError, ValueError, TypeError)
                                   if isinstance(exc, cls)), 'unexpected')
                site = failure_site(exc)
            raise
        finally:
            with self._lock:
                times = self._prompt_times.pop(sid)
                start = times['start']
                self.timings.update(setup_ms=round((start-self._spawned)*1000),
                                    prompt_ms=round((time.monotonic()-start)*1000),
                                    ttft_ms=round((times['first']-start)*1000) if 'first' in times else None)
                self._turn_text.pop(sid, None)
                calls = self._turn_tools.pop(sid)
                self._sleeps.pop(sid)
                self._unregistered.pop(sid)
                details = self._tool_details.pop(sid)
                trace = self._traces.pop(sid)
                self._turn_usage.pop(sid, None)
            if failure:
                summary = 'unsafe_tool ' + diagnostic if diagnostic else 'prompt'
                _LOG.warning('ACP %s outcome=%s strict=%s trace=%s',
                             summary, failure, self.strict,
                             f'{self._proc.pid}.{trace.serial}' if trace else 'off')
                if trace:
                    trace.emit(_LOG, self._proc.pid, summary, site, failure, calls, details,
                               self._diagnostics.directory)

            for tool, _, _, denied in details.values():
                if denied:
                    _LOG.warning('tool_denied connector=acp tool=%s', tool)

    def retire_tool_wait(self, sid):
        """Discard only the disposable peer, never accept its stale answer."""
        with self._lock:
            states = self._turn_tools.get(sid, {}).values()
            if (self._closed or sid in self._unusable_sessions or 'bridge' not in states
                    or any(state not in _SAFE_STATES for state in states)):
                _LOG.warning('ACP retirement blocked reason=unconfirmed_or_inactive')
                return False
            fallback = self.strict and 'denial_echo' in states
            self._unusable_sessions.add(sid)
        self.close()
        if fallback:
            from vibe_bridge.broker import FALLBACK_ONLY
            return FALLBACK_ONLY
        return True

    def close(self):
        closing = time.monotonic()
        # Only peer retirement or turn teardown can close the transport. Serialize cancel and EOF
        # with prompt writes; ordinary request cleanup leaves parked tools alone.
        with self._write_lock:
            if self._closed:
                return
            self._closed = True
            with self._lock:
                active = tuple(self._prompt_ids.values())
                self._prompt_ids.clear()
                self._unusable_sessions.update(active)
            for sid in active:
                notification = {'jsonrpc':'2.0', 'method':'session/cancel', 'params':{'sessionId':sid}}
                with contextlib.suppress(OSError, ValueError):
                    self._proc.stdin.write(json.dumps(notification) + '\n')
                    self._proc.stdin.flush()
            with contextlib.suppress(OSError):
                self._proc.stdin.close()
        # The private process group can outlive its leader and hold both pipes.
        with contextlib.suppress(subprocess.TimeoutExpired):
            self._proc.wait(timeout=self._exit_grace)
        try:
            os.killpg(self._proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        else:
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._proc.wait(timeout=3)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self._proc.pid, signal.SIGKILL)
        self._proc.wait()
        self._reader.join(timeout=2)
        self._stderr_reader.join(timeout=2)
        if self._proc.stdout:
            self._proc.stdout.close()
        if self._proc.stderr:
            self._proc.stderr.close()
        self.timings.setdefault('setup_ms', round((closing-self._spawned)*1000))
        self.timings['cleanup_ms'] = round((time.monotonic()-closing)*1000)
        self.timings['total_ms'] = round((time.monotonic()-self._spawned)*1000)
        logging.getLogger(__name__).info('ACP session exit=%s timings=%s pid=%s', self._proc.returncode, self.timings, self._proc.pid)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
