"""Experimental one-turn context provisioning over the isolated ACP runner."""
from contextlib import contextmanager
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
        def command(files):
            return docker_argv(project=project,vibe=vibe,python=python,sockets=sockets,
                credential=credential,tools=tools,native_names=native_names,system_prompt_file=files.system_path,
                history_file=files.history_path)
        return open_context_session(messages,command_factory=command,cwd='/tmp/work',
                                    mcp_servers=mcp_servers,model=model,scratch=scratch,
                                    native_names=native_names, tools=tools)
    return launch


@contextmanager
def open_context_session(messages, *, command_factory, cwd, mcp_servers, model, scratch=None,
                         native_names=(), tools=()):
    """Launch a fresh Vibe process, import exact history, and select its profile.

    The factory must launch our container runner with both ContextFiles paths as
    read-only mounts. The returned guard is bound to this session and snapshot.
    This does not install a provider or grant tool permissions.
    """
    context=prepare_context(messages)
    # Only the pinned Flash route has been tested end-to-end with both images.
    # Other models may silently replace history images with text placeholders.
    image_content=[row['content'] for row in context.history]+[context.current_user]
    has_image=any(block['type']=='image' for content in image_content if isinstance(content,(str,list)) for block in image_content_blocks(content))
    if has_image and model != 'mistral-5-0-flash':
        raise ContextError('image support is not verified for the selected model')
    with ContextFiles(context, scratch=scratch) as files:
        command=command_factory(files)
        with ACPSession(command, native_names=native_names, tools=tools) as session:
            sid=session.wait_imported_session()
            session.initialize()
            session.load(cwd,sid,mcp_servers)
            session.select_option(sid,'agent','hermes')
            session.select_model(sid,model)
            yield ContextSession(session,sid,BoundContext(context,session,sid),
                                 context.recovery_prompt,context.recovered_tool_calls)
