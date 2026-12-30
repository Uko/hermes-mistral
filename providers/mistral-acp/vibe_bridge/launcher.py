"""Arguments and policy for an isolated, experimental Vibe process."""
import json
from pathlib import Path
from vibe_bridge.policy import checked_policy

IMAGE = 'nikolaik/python-nodejs:python3.11-nodejs20'


def config_toml(tools, *, system_prompt=False, native_names=()):
    policy = checked_policy('3.2.9', bridge_tools=tools, native_names=native_names)
    # A top-level system_prompt_id selects an SDK variant, not a custom file.
    # The custom file is resolved only through an explicitly selected agent profile.
    def toml(value):
        if isinstance(value, bool):
            return 'true' if value else 'false'
        return json.dumps(value, ensure_ascii=True)
    return ''.join(f'{key} = {toml(value)}\n' for key, value in policy.items())


def sandbox_args():
    args = ['docker', 'run', '--rm', '-i', '--network', 'none', '--read-only',
            '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
            '--user', '1000:1000', '--pids-limit', '64',
            '--tmpfs', '/tmp:rw,nosuid,nodev,size=64m',
            '--add-host', 'api.mistral.ai:127.0.0.1']
    return args


def docker_argv(*, project, vibe, python, sockets, credential, tools=(), native_names=(), system_prompt_file=None, history_file=None, cli_name=None):
    if history_file and not system_prompt_file:
        raise ValueError('history requires system prompt')
    paths = [project, vibe, python, sockets, credential] + ([system_prompt_file] if system_prompt_file else []) + ([history_file] if history_file else [])
    if any(not Path(p).is_absolute() or ',' in str(p) or '\n' in str(p) for p in paths):
        raise ValueError('mount paths must be absolute and not contain commas or newlines')
    # Validate tool names before constructing a child.
    native_names=sorted(native_names)
    config_toml(tools,native_names=native_names)
    args = sandbox_args()
    destinations = ['/project', '/vibe', '/python', '/sockets', '/credential'] + (['/system-prompt'] if system_prompt_file else []) + (['/history'] if history_file else [])
    for src, dst in zip(paths, destinations):
        args += ['--mount', f'type=bind,src={src},dst={dst},readonly']
    args += ['--env', 'HOME=/tmp/home', '--env', 'VIBE_HOME=/tmp/vibe',
             '--env', 'TMPDIR=/tmp', '--env', 'PYTHONPATH=/project:/vibe/lib/python3.14/site-packages',
             '--env', 'VIBE_AUTH_MECHANISM=api_key', '--env', 'VIBE_ENABLE_TELEMETRY=false',
             '--env', 'VIBE_BRIDGE_TOOLS=' + json.dumps(list(tools)),
             '--env', 'VIBE_BRIDGE_NATIVE_TOOLS=' + json.dumps(native_names),
             '--entrypoint', '/python/bin/python3.14', IMAGE, '-m', 'vibe_bridge.container_runner']
    if cli_name is not None:
        args[2:2] = ['--name', cli_name, '--pull=never']
        args[-1] = 'mistral_cli.runner'
    return args
