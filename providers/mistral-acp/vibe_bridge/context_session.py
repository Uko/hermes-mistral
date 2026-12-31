"""Experimental one-turn context provisioning over the isolated ACP runner."""
from contextlib import contextmanager, ExitStack
import time
from dataclasses import dataclass
from vibe_bridge.acp_session import ACPSession
from vibe_bridge.context_handoff import ContextFiles, BoundContext, prepare_context, ContextError, image_content_blocks
from vibe_bridge.launcher import docker_argv

@dataclass(frozen=True)
class ContextSession:
    session: ACPSession
    sid: str
    guard: BoundContext
    recovery_prompt: str | None = None
    recovered_tool_calls: tuple = ()

def container_session_factory(*, project, vibe, python, sockets, credential, tools, mcp_servers, native_names=(), timeouts=None, scratch=None):
    """Bind the exact staged system/history into a fresh restricted runner."""
    def launch(messages, model):
        def command(files, stack):
            from vibe_bridge.warm_pool import lease
            cold = docker_argv(project=project,vibe=vibe,python=python,sockets=sockets,
                credential=credential,tools=tools,native_names=native_names,system_prompt_file=files.system_path,
                history_file=files.history_path)
            return stack.enter_context(lease(project=project, vibe=vibe, python=python, sockets=sockets,
                credential=credential, tools=tools, native_names=native_names, files=files, cold=cold))
        return open_context_session(messages,container=True,command_factory=command,cwd='/tmp/work',
                                    mcp_servers=mcp_servers,model=model,scratch=scratch,
                                    native_names=native_names, tools=tools)
    return launch


@contextmanager
def open_context_session(messages, *, command_factory, cwd, mcp_servers, model, scratch=None, container=False,
                         native_names=(), tools=()):
    """Launch a fresh Vibe process, import exact history, and select its profile.

    The factory must launch our container runner with both ContextFiles paths as
    read-only mounts. The returned guard is bound to this session and snapshot.
    This does not install a provider or grant tool permissions.
    """
    started = time.monotonic()
    context=prepare_context(messages)
    # Only the pinned Flash route has been tested end-to-end with both images.
    # Other models may silently replace history images with text placeholders.
    image_content=[row['content'] for row in context.history]+[context.current_user]
    has_image=any(block['type']=='image' for content in image_content if isinstance(content,(str,list)) for block in image_content_blocks(content))
    if has_image and model != 'mistral-5-0-flash':
        raise ContextError('image support is not verified for the selected model')
    with ContextFiles(context, scratch=scratch) as files:
        with ExitStack() as stack:
            if container:
                command, frame, stats, refill = command_factory(files, stack)
            else:
                command, frame, stats, refill = command_factory(files), None, {}, None
            session = stack.enter_context(ACPSession(command, native_names=native_names, tools=tools))
            session.timings.update(stats)
            if frame is not None:
                session._send(frame)
                frame.clear()
            session.timings['stage_ms'] = round((time.monotonic()-started)*1000)

            def measure(name, operation, *args):
                before = time.monotonic()
                try:
                    return operation(*args)
                except Exception:
                    session.timings['failed_phase'] = name
                    raise
                finally:
                    session.timings[name+'_ms'] = round((time.monotonic()-before)*1000)

            sid = measure('import', session.wait_imported_session)
            measure('initialize', session.initialize)
            measure('load', session.load, cwd, sid, mcp_servers)
            measure('agent', session.select_option, sid, 'agent', 'hermes')
            measure('model', session.select_model, sid, model)
            if refill is not None:
                refill()
            yield ContextSession(session,sid,BoundContext(context,session,sid),
                                 context.recovery_prompt,context.recovered_tool_calls)
