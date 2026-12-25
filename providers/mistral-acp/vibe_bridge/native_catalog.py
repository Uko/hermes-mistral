"""Discover the pinned Vibe runtime's names without exposing host tools or secrets."""
import json
from pathlib import Path
import re
import subprocess
import sys

from vibe_bridge.launcher import IMAGE


def _catalog_inside_container():
    from importlib.metadata import version
    if version('mistral-vibe') != '3.2.7':
        raise RuntimeError('Vibe version not reviewed')
    from vibe.core.tools.manager import _tool_classes_of, _BUILTIN_PACKAGE
    from vibe.core.paths import DEFAULT_TOOL_DIR
    from mistralai.vibe.harness.core.protocol import RUNTIME_BUILTIN_TOOL_NAMES
    paths=sorted(DEFAULT_TOOL_DIR.path.glob('*.py'))
    if not paths or not RUNTIME_BUILTIN_TOOL_NAMES:
        raise RuntimeError('Vibe native catalog is unavailable')
    classes=[]
    for path in paths:
        if not path.name.startswith('_'):
            classes.extend(_tool_classes_of(f'{_BUILTIN_PACKAGE}.{path.stem}'))
    if not classes:
        raise RuntimeError('Vibe native catalog is empty')
    names={cls.get_name() for cls in classes}
    names.update(name.rsplit('.',1)[-1] for name in RUNTIME_BUILTIN_TOOL_NAMES)
    if not all(isinstance(name,str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}',name) for name in names):
        raise RuntimeError('unsupported Vibe native tool name')
    print(json.dumps(sorted(names)))


def discover_native_tools(*, project, vibe, python):
    paths=(project,vibe,python)
    if any(not Path(p).is_absolute() or ',' in str(p) or '\n' in str(p) for p in paths):
        raise ValueError('mount paths must be absolute and not contain commas or newlines')
    args=['docker','run','--rm','--network','none','--read-only','--cap-drop','ALL',
          '--security-opt','no-new-privileges','--user','1000:1000','--pids-limit','64',
          '--tmpfs','/tmp:rw,nosuid,nodev,size=64m']
    for src,dst in zip(paths,('/project','/vibe','/python')):
        args.extend(['--mount',f'type=bind,src={src},dst={dst},readonly'])
    args.extend(['--env','HOME=/tmp','--env','VIBE_HOME=/tmp/vibe','--env','TMPDIR=/tmp',
                 '--env','PYTHONDONTWRITEBYTECODE=1','--env','VIBE_ENABLE_TELEMETRY=false',
                 '--env','PYTHONPATH=/project:/vibe/lib/python3.14/site-packages',
                 '--entrypoint','/python/bin/python3.14',IMAGE,'-m','vibe_bridge.native_catalog'])
    try:
        result=subprocess.run(args,check=True,capture_output=True,text=True,timeout=60)
        names=json.loads(result.stdout)
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        raise RuntimeError('Vibe native tool discovery failed') from exc
    if not isinstance(names,list) or not names or any(not isinstance(n,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}',n) for n in names):
        raise RuntimeError('invalid Vibe native tool catalog')
    return frozenset(names)


if __name__=='__main__':
    _catalog_inside_container()
