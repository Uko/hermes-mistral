"""Host-local stock of blank containers. Every claim consumes a slot forever."""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
from functools import partial
import shutil
import subprocess
import tempfile
import threading
import time

from vibe_bridge.launcher import IMAGE, sandbox_args

LOG = logging.getLogger(__name__)
PY = '/python/bin/python3.14'
LIB = 'PYTHONPATH=/project:/vibe/lib/python3.14/site-packages'


@dataclass(frozen=True)
class Backend:
    name: str
    runner: str
    packages: tuple[str, ...]
    routes: tuple[str, ...]


ACP = Backend('ACP', 'vibe_bridge.container_runner', ('vibe_bridge',),
              ('inference.sock', 'mcp.sock'))
CLI = Backend('CLI', 'mistral_cli.runner', ('vibe_bridge', 'mistral_cli'),
              ('inference.sock',))


def docker(*args, timeout=4):
    return subprocess.run(['docker', *args], capture_output=True, timeout=timeout,
                          stdin=subprocess.DEVNULL, text=True, check=True).stdout.strip()


def start(root, project, vibe, python, ttl, backend=ACP):
    slot = Path(tempfile.mkdtemp(dir=root, prefix='idle-'))
    try:
        for package in backend.packages:
            shutil.copytree(project[package], slot/'code'/package,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        (slot/'routes').mkdir()
        args = sandbox_args()[2:]
        args.remove('-i')
        if backend == CLI:
            args.append('--pull=never')
        for path, target in [(slot/'code','project'), (slot/'routes','sockets'),
                             (vibe,'vibe'), (python,'python')]:
            args += ['--mount', f'type=bind,src={path},dst=/{target},readonly']
        cid = docker('run', '-d', '--label', backend.name.lower()+'.blank='+root.name, *args, '--env', LIB, '--env', 'HOME=/tmp/home',
                     '--env', 'VIBE_HOME=/tmp/vibe', '--env', 'VIBE_ENABLE_TELEMETRY=false',
                     '--env', 'VIBE_AUTH_MECHANISM=api_key', '--entrypoint', PY, IMAGE,
                     '-m', backend.runner, 'standby', str(ttl), timeout=25)
        (slot/'id').write_text(cid)
    except Exception:
        shutil.rmtree(slot, ignore_errors=True)
        raise


def retire(slot, cid):
    try:
        docker('rm', '-f', cid, timeout=10)
    except (OSError, subprocess.SubprocessError):
        # --rm normally removed it already.
        pass
    shutil.rmtree(slot, ignore_errors=True)


def inventory(root, backend=ACP):
    running = set(docker('ps', '-q', '--no-trunc', '--filter', 'label='+backend.name.lower()+'.blank='+root.name).split())
    for slot in sorted(root.glob('idle-*')):
        cid = (slot/'id').read_text() if (slot/'id').is_file() else ''
        if cid not in running:
            shutil.rmtree(slot)
            continue
        yield slot, cid


def checkout(root, sockets, backend=ACP):
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for slot, cid in inventory(root, backend):
            try:
                docker('exec', cid, '/usr/bin/test', '-S', '/tmp/claim.sock')
            except subprocess.CalledProcessError:
                continue
            active = slot.with_name('used-'+slot.name[5:])
            slot.rename(active)
            try:
                for name in backend.routes:
                    os.link(Path(sockets)/name, active/'routes'/name)
            except Exception:
                retire(active, cid)
                raise
            return active, cid


def replenish(root, project, vibe, python, size, ttl, backend):
    # Recount under the same lock, after model selection. Never make a waiting
    # user compete with a speculative client's imports during initialization.
    def refill():
        try:
            with (root/'lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                for _ in range(size-len(list(inventory(root, backend)))):
                    start(root, project, vibe, python, ttl, backend)
        except Exception as exc:
            LOG.warning('%s refill failed type=%s', backend.name, type(exc).__name__)
    try:
        threading.Thread(target=refill, daemon=True).start()
    except RuntimeError:
        LOG.warning('%s refill unavailable', backend.name)


@contextmanager
def reserve(backend, *, project, vibe, python, sockets, cold):
    prefix = 'MISTRAL_' + backend.name + '_'
    path = os.getenv(prefix+'POOL_DIR')
    chosen = None
    refill = None
    mode = 'disabled'
    before = time.monotonic()
    if path:
        try:
            size = int(os.getenv(prefix+'POOL_SIZE', '1'))
            ttl = int(os.getenv(prefix+'IDLE_SECONDS', '3600'))
            if not 0 <= size <= 8 or not 1 <= ttl <= 86400:
                raise ValueError('pool bounds')
            if size:
                root = Path(path)
                if not root.is_absolute() or ',' in path or root.is_symlink():
                    raise ValueError('pool directory')
                st = root.stat()
                if st.st_uid != os.getuid() or st.st_mode & 0o077:
                    raise ValueError('pool permissions')
                # Use stable source paths: refill can outlive the request directory.
                sources = {pkg: Path(project[pkg]) if isinstance(project, dict) else Path(project)/pkg
                           for pkg in backend.packages}
                key = hashlib.sha256(str((backend, IMAGE, vibe, python, ttl)).encode())
                for pkg, directory in sources.items():
                    for source in sorted(directory.rglob('*.py')):
                        key.update(str(Path(pkg)/source.relative_to(directory)).encode())
                        key.update(source.read_bytes())
                root = root/key.hexdigest()
                root.mkdir(mode=0o700, exist_ok=True)
                mode = 'cold'
                refill = partial(replenish, root, sources, vibe, python, size, ttl, backend)
                chosen = checkout(root, sockets, backend)
        except BlockingIOError:
            mode = 'busy'
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            LOG.warning('%s pool unavailable type=%s', backend.name, type(exc).__name__)
            mode = 'unavailable'
    stats = {'pool':mode, 'checkout_ms':round((time.monotonic()-before)*1000)}
    if chosen is None:
        yield cold, stats, refill
        return
    slot, cid = chosen
    try:
        stats['pool'] = 'warm'
        yield ['docker','exec','-i',cid,PY,'-m','vibe_bridge.standby','attach'], stats, refill
    finally:
        retire(slot, cid)


@contextmanager
def lease(*, project, vibe, python, sockets, credential, tools, native_names, files, cold):
    """ACP framing stays separate from checkout and the CLI wire format."""
    with reserve(ACP, project=project, vibe=vibe, python=python, sockets=sockets,
                 cold=cold) as (command, stats, refill):
        frame = None
        if stats['pool'] == 'warm':
            frame = dict(key=Path(credential).read_text().strip(), tools=list(tools), native=sorted(native_names),
                         system=Path(files.system_path).read_text(), history=json.loads(Path(files.history_path).read_text()))
        yield command, frame, stats, refill
