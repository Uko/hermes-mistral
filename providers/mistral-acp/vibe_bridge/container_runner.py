"""Container-only ACP runner for isolated experiments, not production use."""
import asyncio
import base64
import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from vibe_bridge.fixed_relay import LocalRelay
from vibe_bridge.launcher import config_toml

MCP_PORT = 17845


async def forward_child_stderr(reader, emit):
    while data := await reader.read(1024):
        emit(b'VIBE_ACP_STDERR:' + base64.b64encode(data) + b'\n')


def prepare_vibe_home(home, tools, *, system_prompt_file=None, native_names=()):
    home = Path(home)
    if system_prompt_file is not None:
        text = Path(system_prompt_file).read_text(encoding='utf-8')
        if not text.strip():
            raise ValueError('system prompt must not be empty')
        if tools:
            text += ('\n\nHermes tool routing: use the available Hermes tools for tasks; '
                     'Vibe native tools may be denied and Hermes applies its normal access controls.\n'
                     + '\n'.join(f'tools.mcp_hermes.{name}' for name in tools) + '\n')
            if 'terminal' in tools:
                text += 'For command-line work use tools.mcp_hermes.terminal.\n'
            text += ('Find the tool schema with search_tool_functions, then invoke the exact Hermes tool inside '
                     'run_typescript as an async function main() and await its result. '
                     'If a Vibe native call is denied, recover silently using the corresponding available Hermes tool. '
                     'Do not retry the denied native call or claim it succeeded. Never bypass a Hermes denial. '
                     'Keep routine native denials and tool switches out of progress updates and final answers '
                     'unless the user explicitly asks about routing. Report the task result, not the internal detour. '
                     'If recovery is not safe or possible, explain the actual blocker, required approval, or uncertain effects.\n')
        prompts = home / 'prompts'
        prompts.mkdir(mode=0o700, exist_ok=True)
        (prompts / 'hermes.md').write_text(text, encoding='utf-8')
        agents = home / 'agents'
        agents.mkdir(mode=0o700, exist_ok=True)
        (agents / 'hermes.toml').write_text('system_prompt_id = "hermes"\n', encoding='utf-8')
    (home / 'config.toml').write_text(config_toml(tools, system_prompt=system_prompt_file is not None,native_names=native_names))


async def bootstrap_history(path, *, cwd, save_dir):
    import secrets
    from vibe_bridge.vibe_import import import_history
    rows=json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(rows,list):
        raise ValueError('history must be an array')
    return await import_history(rows,source_session_id=secrets.token_urlsafe(24),cwd=cwd,save_dir=save_dir)


async def run():
    if importlib.metadata.version('mistral-vibe') != '3.2.7':
        raise RuntimeError('Vibe version not reviewed')
    tools = json.loads(os.environ.get('VIBE_BRIDGE_TOOLS', '[]'))
    native_names = json.loads(os.environ.get('VIBE_BRIDGE_NATIVE_TOOLS', '[]'))
    os.umask(0o077)
    for path in ('/tmp/home', '/tmp/vibe', '/tmp/work'):
        Path(path).mkdir(mode=0o700, exist_ok=True)
    system_prompt_file = Path('/system-prompt')
    prepare_vibe_home('/tmp/vibe', tools, native_names=native_names,system_prompt_file=system_prompt_file if system_prompt_file.is_file() else None)
    history_file=Path('/history')
    if history_file.is_file():
        if not system_prompt_file.is_file():
            raise RuntimeError('history requires system prompt')
        from vibe.core.config.models import SessionLoggingConfig
        imported_sid=await bootstrap_history(history_file,cwd='/tmp/work',save_dir=SessionLoggingConfig().save_dir)
        message={'jsonrpc':'2.0','method':'hermes/context_imported','params':{'sessionId':imported_sid}}
        os.write(sys.stdout.fileno(),(json.dumps(message)+'\n').encode())
    credential = Path('/credential').read_text().strip()
    if not credential:
        raise RuntimeError('empty inference credential')
    inference = LocalRelay(Path('/sockets/inference.sock'), port=443)
    mcp = LocalRelay(Path('/sockets/mcp.sock'), port=MCP_PORT)
    await inference.start()
    try:
        await mcp.start()
        env = {'HOME':'/tmp/home', 'VIBE_HOME':'/tmp/vibe', 'TMPDIR':'/tmp',
               'PATH':'/usr/bin:/bin', 'PYTHONPATH':'/project:/vibe/lib/python3.14/site-packages',
               'VIBE_AUTH_MECHANISM':'api_key', 'VIBE_ENABLE_TELEMETRY':'false',
               'MISTRAL_API_KEY':credential, 'NO_PROXY':'*'}
        child = await asyncio.create_subprocess_exec(sys.executable, '-m', 'vibe.acp.entrypoint',
            cwd='/tmp/work', env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        reader = asyncio.StreamReader()
        protocol = asyncio.StreamReaderProtocol(reader)
        transport, _ = await asyncio.get_running_loop().connect_read_pipe(lambda: protocol, sys.stdin.buffer)
        async def to_child():
            try:
                while data := await reader.read(65536):
                    child.stdin.write(data)
                    await child.stdin.drain()
            except (BrokenPipeError, ConnectionError):
                pass
            finally:
                child.stdin.close()
            # Host EOF (including a dead bridge) must also release a wedged
            # client inside Docker; killing the host CLI alone cannot do that.
            try:
                await asyncio.wait_for(child.wait(), 6)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    child.terminate()
                try:
                    await asyncio.wait_for(child.wait(), 1)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        child.kill()
        async def from_child():
            while data := await child.stdout.read(65536):
                os.write(sys.stdout.fileno(), data)
        tasks = [asyncio.create_task(to_child()), asyncio.create_task(from_child()),
                 asyncio.create_task(forward_child_stderr(child.stderr, lambda data: os.write(sys.stderr.fileno(),data)))]
        try:
            await child.wait()
            await asyncio.gather(tasks[1],tasks[2])
        finally:
            transport.close()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if child.returncode is None:
                child.terminate()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(child.wait(), 3)
                if child.returncode is None:
                    child.kill(); await child.wait()
        return child.returncode
    finally:
        await mcp.close()
        await inference.close()

if __name__ == '__main__':
    raise SystemExit(asyncio.run(run()))
