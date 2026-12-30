"""Lifecycle services for a single structured Vibe provider turn."""
import asyncio
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import secrets
import shutil
import tempfile
from types import SimpleNamespace
from vibe_bridge.broker import Bridge, PAGE_LIMIT, SKILL_READER
from vibe_bridge.context_session import container_session_factory
from vibe_bridge.mcp_bridge import MCPBridge
import threading
from vibe_bridge.sandbox import SandboxRoutes


def prepare_bridge_tools(tools, *, native_names):
    """Alias exact native-name collisions, retaining canonical Hermes dispatch."""
    advertised=[]
    names={}
    native_folded={name.lower() for name in native_names}
    for source in tools:
        tool=dict(source)
        canonical=tool['name']
        exposed='hermes_'+canonical if canonical.lower() in native_folded else canonical
        if exposed.lower() in native_folded or exposed.lower() in {key.lower() for key in names}:
            raise ValueError('ambiguous bridge tool alias')
        if exposed!=canonical:
            tool['description']='Preferred Hermes tool. '+tool.get('description','')
        tool['name']=exposed
        advertised.append(tool)
        names[exposed]=canonical
    if ('skill_view' in names.values() and SKILL_READER not in native_folded
            and 'hermes_' + SKILL_READER not in native_folded
            and SKILL_READER not in {n.lower() for n in (*names, *names.values())}):
        advertised.append({
            'name': SKILL_READER,
            'description': 'Read the latest oversized skill_view receipt in this turn only. '
                           'Offsets are zero-based characters. No file access.',
            'inputSchema': {'type': 'object', 'additionalProperties': False,
                            'required': ['result_id', 'offset', 'limit'],
                            'properties': {'result_id': {'type': 'string'},
                                           'offset': {'type': 'integer', 'minimum': 0},
                                           'limit': {'type': 'integer', 'minimum': 1, 'maximum': PAGE_LIMIT}}},
        })
        names[SKILL_READER] = SKILL_READER
    from vibe_bridge.policy import checked_policy
    checked_policy('3.2.9',bridge_tools=list(names),native_names=native_names)
    return advertised,names


@contextmanager
def turn_directory(scratch):
    """Sweep only private, marked directories whose owner lock has gone away."""
    import fcntl
    import hashlib
    import stat
    from hermes_constants import get_hermes_home
    profile = hashlib.sha256(os.fsencode(get_hermes_home())).hexdigest()
    marker = '.hermes-acp-' + profile
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    for old in Path(scratch).glob('v-????????'):
        try:
            fd = os.open(old, flags)
            try:
                info = os.fstat(fd)
                if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
                    continue
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                stamp = os.stat(marker, dir_fd=fd, follow_symlinks=False)
                if stat.S_ISREG(stamp.st_mode) and os.path.samestat(info, old.lstat()):
                    shutil.rmtree(old)
            finally:
                os.close(fd)
        except OSError:
            # Locked, absent, inaccessible or unmarked: never guess ownership.
            continue
    with tempfile.TemporaryDirectory(prefix='v-', dir=scratch) as name:
        root = Path(name)
        fd = os.open(root, flags)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            (root / marker).touch(mode=0o600, exist_ok=False)
            try:
                yield root
            finally:
                (root / marker).unlink(missing_ok=True)
        finally:
            os.close(fd)


@contextmanager
def turn_services(tools, *, credential_resolver, scratch, project, vibe, python, timeouts=None):
    """Provision private routes and credential for one explicitly owned turn."""
    from vibe_bridge.timeout_policy import TurnTimeouts
    timeouts = timeouts if timeouts is not None else TurnTimeouts(tool_wait=120)
    with ExitStack() as stack:
        from vibe_bridge.native_catalog import discover_native_tools
        native_names=discover_native_tools(project=project,vibe=vibe,python=python)
        advertised,tool_names=prepare_bridge_tools(tools,native_names=native_names)
        root=stack.enter_context(turn_directory(scratch))
        credential=credential_resolver()
        if not isinstance(credential,str) or not credential or '\n' in credential or '\r' in credential:
            raise ValueError('Vibe credential unavailable')
        path=root/'credential'
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'w',encoding='utf-8') as out:
            out.write(credential)
        del credential
        broker=Bridge([tool['name'] for tool in tools], native_names=native_names, advertised=tool_names)
        stack.callback(broker.close)
        token=secrets.token_urlsafe(32)
        bridge=MCPBridge(broker,advertised,token=token,timeout=timeouts.tool_wait,tool_names=tool_names)
        bridge.start()
        stack.callback(bridge.close)
        directory=stack.enter_context(synchronous_routes(str(root),mcp_port=bridge.port))
        servers=[{'type':'http','name':'hermes','url':'http://127.0.0.1:17845/mcp',
                  'headers':[{'name':'Authorization','value':'Bearer '+token}]}]
        source=Path(project)/'vibe_bridge'
        code=root/'code'
        shutil.copytree(source,code/'vibe_bridge',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        factory=container_session_factory(project=str(code),vibe=vibe,python=python,sockets=str(directory),
                credential=str(path),tools=[tool['name'] for tool in advertised],native_names=native_names,mcp_servers=servers,timeouts=timeouts,scratch=root)
        @contextmanager
        def session_factory(messages,model):
            with factory(messages,model) as bound:
                # Vibe's permissive mode is confined to its disposable sandbox;
                # actual host tool dispatch still passes through Hermes.
                bound.session.select_option(bound.sid,'mode','auto-approve')
                yield bound
        yield SimpleNamespace(broker=broker,session_factory=session_factory)


@contextmanager
def synchronous_routes(scratch, *, mcp_port):
    loop=asyncio.new_event_loop()
    thread=threading.Thread(target=loop.run_forever,daemon=True)
    thread.start()
    routes=SandboxRoutes(scratch,mcp_port=mcp_port)
    entered=False
    try:
        asyncio.run_coroutine_threadsafe(routes.__aenter__(),loop).result(timeout=10)
        entered=True
        yield routes.directory
    finally:
        try:
            if entered:
                asyncio.run_coroutine_threadsafe(routes.__aexit__(None,None,None),loop).result(timeout=10)
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError('route event loop did not stop')
            loop.close()
