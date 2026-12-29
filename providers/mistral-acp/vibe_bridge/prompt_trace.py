"""Failure-only ACP flight recorder. Never retain payloads or format peer text."""
import itertools
import os
import tempfile
import time

_serial = itertools.count(1)
_CODES = ('unknown_skill', 'invalid_skill_content', 'skill_read_failed', 'sandbox_lost',
          'tool_denied', 'permission_denied', 'tool_not_found', 'tool_disabled',
          'invalid_arguments', 'invalid_params', 'timeout', 'tool_error', 'capability_unavailable', 'invalid_tool_call',
          'command_failed', 'tool_execution_error', 'cancelled', 'internal_error', 'unknown_tool')


def _output(update):
    if 'rawOutput' not in update:
        return 'absent'
    out = update['rawOutput']
    if not isinstance(out, dict):
        return 'null' if out is None else type(out).__name__
    nested = isinstance(out.get('error'), dict)
    source = out['error'] if nested else out
    code = source.get('code')
    if code not in _CODES and not (type(code) is int and -32768 <= code <= 599):
        code = 'other' if 'code' in source else 'absent'
    path = 'error.code' if nested else 'code'
    return f'dict {path}={code}'


def failure_site(exc):
    # Walk code locations only: traceback text can contain credentials.
    frames = []
    tb = exc.__traceback__
    while tb:
        frame = tb.tb_frame
        if frame.f_globals.get('__name__') == 'vibe_bridge.acp_session':
            frames.append(f'acp_session:{frame.f_code.co_name}:{tb.tb_lineno}')
        tb = tb.tb_next
    return '>'.join(frames[-6:]) or 'outside_transport'


class PromptTrace:
    def __init__(self, start, native_names, tools):
        self.serial = next(_serial)
        self.start = start
        self.native = native_names
        self.tools = tools
        self.routes = {'mcp_hermes.hermes_' + tool for tool in tools}
        self.calls = {}
        self.sequence = self.dropped = 0

    def record(self, cid, update, transition):
        self.sequence += 1
        if cid not in self.calls and len(self.calls) >= 64:
            self.dropped += 1
            return
        history = self.calls.setdefault(cid, [])
        meta = update.get('_meta')
        name = meta.get('tool_name') if isinstance(meta, dict) else None
        label = 'missing' if name is None else 'unregistered'
        if isinstance(name, str):
            if name in self.native:
                label = 'native:' + name
            elif name.startswith('mcp_hermes.'):
                label = name if name in self.routes else 'bridge:unregistered'
            elif name in self.tools:
                label = 'bare:' + name
        effect = meta.get('effect_kind') if isinstance(meta, dict) else None
        if effect not in ('tool', 'file_read', 'file_write', 'file_edit', 'shell', 'command', 'search', 'skill', 'web_search'):
            effect = 'missing' if effect is None else 'other'
        if len(history) == 8:
            history.pop(2)  # keep the opening pair and the six latest events
            self.dropped += 1
        ms = round((time.monotonic() - self.start) * 1000)
        history.append(f'#{self.sequence} ms={ms} {transition} route={label} effect={effect} output={_output(update)}')

    def emit(self, logger, pid, summary, site, failure, calls, details, directory):
        lines = []

        def record(template, *args):
            logger.debug(template, *args)
            lines.append(template % args)

        key = f'pid={pid} trace={pid}.{self.serial}'
        record('ACP %s %s failure=%s site=%s events=%d dropped=%d',
                       summary, key, failure, site, self.sequence, self.dropped)
        for ordinal, (cid, events) in enumerate(self.calls.items(), 1):
            tool, _, reason, denied = details.get(cid, ('missing', None, 'no_update', False))
            state = calls.get(cid, 'unseen')
            if state in ('bridge', 'discovery', 'checkpoint', 'denied', 'preflight_refused', 'not_started', 'read_failed'):
                reason = state
            record('ACP %s call=%d tool=%s final=%s reason=%s denied=%s %s',
                           key, ordinal, tool, state, reason, denied, ' | '.join(events))
        # Hermes may filter DEBUG at its file handler. Keep a separate bounded
        # profile-local copy without changing root logging or capturing payloads.
        try:
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=directory,
                                             prefix='acp-trace-', suffix='.log', delete=False) as out:
                out.write('\n'.join(lines) + '\n')
            paths = sorted(directory.glob('acp-trace-????????.log'), key=lambda p: p.lstat().st_mtime)
            for path in paths[:-100]:
                if path.is_file() and not path.is_symlink() and path.stat().st_uid == os.getuid():
                    path.unlink(missing_ok=True)
        except OSError:
            logger.warning('ACP trace file unavailable: %s', key)