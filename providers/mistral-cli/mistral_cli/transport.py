"""One isolated container per completion. No automatic retry or tool dispatch."""

import asyncio
import json
import logging
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from vibe_bridge import launcher
from vibe_bridge.fixed_relay import FixedRelay
from vibe_bridge.timeout_policy import TurnTimeouts
from vibe_bridge.warm_pool import CLI, reserve
from . import CLIError

from .protocol import request

LOG = logging.getLogger(__name__)


def runner_error(event):
    from .hook import safe_name

    reason = event.get("reason")
    messages = {
        "empty_response": "empty response: Vibe returned neither text nor tool calls",
        "invalid_call": "malformed tool call: expected an object",
        "undeclared_tool": "tool was not advertised by Hermes",
        "invalid_call_id": "missing or invalid tool call ID",
        "duplicate_call_id": "duplicate tool call ID in this response",
        "invalid_arguments_json": "tool arguments contain invalid JSON",
        "invalid_arguments_type": "tool arguments must be a JSON object",
        "repeated_operation": "operation already completed; stopped to prevent a repeat",
        "turn_failed": "turn failed or did not complete",
        "extra_dispatch": "unexpected tool dispatch without a tool request",
        "bad_handoff": "tool handoff did not stop at the required turn limit",
        "dispatch_mismatch": "tool dispatch ID, name or arguments did not match",
        "missing_dispatch": "missing tool dispatch",
        "unexpected_abort": "unexpected agent socket abort",
        "server_version": "unexpected app-server version",
        "session_id": "resumed session ID mismatch",
        "configuration": "agent socket, model or reasoning configuration not confirmed",
        "text_mismatch": "final answer differs from streamed text",
        "length_tools": "truncated turn with pending tools",
        "package_version": "unexpected Vibe package version",
        "turn_mismatch": "completed turn ID does not match the requested turn",
        "socket_failed": "agent socket protocol or communication failed",
        "missing_pre_llm": "missing pre-inference confirmation",
        "tool_denied": "tool denied before execution; not in the advertised Hermes catalogue",
    }
    message = messages.get(reason) if isinstance(reason, str) else None
    if message is None:
        kind = safe_name(event.get("error"))
        lines = event.get("lines")
        locations = (
            [n for n in lines[:8] if type(n) is int and 0 < n < 100000]
            if isinstance(lines, list)
            else []
        )
        message = f"{kind} at {locations}"
    elif reason == "tool_denied" or event.get("tool"):
        message = f"{safe_name(event.get('tool'))}: {message}"
    return CLIError("Vibe CLI runner: " + message)


class Job:
    def __init__(self, client, req):
        self.client = client
        self.req = req
        self.events = queue.SimpleQueue()
        self.cancelled = threading.Event()
        self.name = "mistral-cli-" + uuid.uuid4().hex
        self.thread = threading.Thread(target=self.run, daemon=True)

        # Capture the turn owner before switching to the transport thread.
        self.owner = None
        self.budget = None
        if req.get("names"):
            try:
                from agent.subagent_lifecycle import get_active_subagent_parent
            except ImportError:
                return
            self.owner = get_active_subagent_parent()
            self.budget = getattr(self.owner, "iteration_budget", None)

    def authorize(self):
        agent, self.owner = self.owner, None
        budget = getattr(agent, "iteration_budget", None)
        return bool(
            budget is not None
            and budget is self.budget
            and not self.cancelled.is_set()
            and getattr(agent, "provider", None) == "mistral-cli"
            and not getattr(agent, "_interrupt_requested", True)
            and not getattr(agent, "_budget_grace_call", False)
            and getattr(agent, "_api_call_count", 0)
            < getattr(agent, "max_iterations", 0)
            and budget.consume()
        )

    def cancel(self):
        self.cancelled.set()

    def run(self):
        try:
            with tempfile.TemporaryDirectory(prefix="cli-") as tmp:
                asyncio.run(self.invoke(Path(tmp)))
        except Exception as exc:
            self.events.put(CLIError("Vibe CLI transport: " + type(exc).__name__))
        finally:
            self.events.put(None)

    async def invoke(self, root):
        sockets = root / "s"
        sockets.mkdir(mode=0o700)
        sources = {
            src.name: src
            for src in (Path(launcher.__file__).parent, Path(__file__).parent)
        }
        relay = FixedRelay(sockets / "inference.sock", "api.mistral.ai", 443)
        await relay.start()
        try:
            if self.cancelled.is_set():
                return
            started = time.monotonic()
            with reserve(
                CLI, project=sources, sockets=sockets, cold=None, **self.client.settings
            ) as (args, stats, refill):
                warm = args is not None
                if not warm:
                    args = self.cold_args(root, sockets, sources)
                if self.cancelled.is_set():
                    return
                LOG.info(
                    "CLI pool=%s checkout_ms=%d", stats["pool"], stats["checkout_ms"]
                )
                self.started = started
                await self.launch(args, warm, refill)
        finally:
            await relay.close()

    def cold_args(self, root, sockets, sources):
        key = root / "key"
        key.touch(mode=0o600)
        key.write_text(self.client._key)
        code = root / "code"
        for src in sources.values():
            shutil.copytree(
                src,
                code / src.name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        return launcher.docker_argv(
            project=str(code),
            sockets=str(sockets),
            credential=str(key),
            cli_name=self.name,
            **self.client.settings,
        )

    async def launch(self, args, warm, refill):
        proc = await asyncio.create_subprocess_exec(
            *args, stdin=-1, stdout=-1, stderr=-3, limit=16777216
        )
        try:
            async with asyncio.timeout(TurnTimeouts().turn):
                task = asyncio.create_task(self.exchange(proc, warm, refill))
                try:
                    while not task.done():
                        if self.cancelled.is_set():
                            return
                        await asyncio.wait([task], timeout=0.1)
                    await task
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            if proc.returncode and not warm:
                subprocess.run(
                    ["docker", "rm", "-f", self.name],
                    timeout=10,
                    stdout=-3,
                    stderr=-3,
                    check=False,
                )

    async def exchange(self, proc, warm, refill):
        frame = dict(self.req, credential=self.client._key) if warm else self.req
        proc.stdin.write(json.dumps(frame).encode() + b"\n")
        await proc.stdin.drain()
        corrected = False
        final = None
        while line := await asyncio.wait_for(
            proc.stdout.readline(), TurnTimeouts().model_idle
        ):
            event = json.loads(line)
            if event.get("ready") is True:
                LOG.info(
                    "CLI ready_ms=%d preload_ms=%d idle_ms=%d",
                    round((time.monotonic() - self.started) * 1000),
                    event.get("preload_ms", 0),
                    event.get("idle_ms", 0),
                )
                if refill is not None:
                    refill()
                    refill = None
            elif "correction" in event and final is None and not corrected:
                from .hook import safe_name

                corrected = self.authorize()
                LOG.info(
                    "CLI native denial tool=%s correction_granted=%s",
                    safe_name(event["correction"]),
                    corrected,
                )
                proc.stdin.write(b"yes\n" if corrected else b"no\n")
                await proc.stdin.drain()
                proc.stdin.close()
            elif "error" in event:
                error = runner_error(event)
                if event.get("reason") == "tool_denied":
                    from .hook import safe_name

                    LOG.warning(
                        "tool_denied connector=cli tool=%s",
                        safe_name(event.get("tool")),
                    )
                else:
                    LOG.warning("%s", error)
                self.events.put(error)
            elif "delta" in event and final is None:
                self.events.put(event)
            elif "answer" in event and final is None:
                final = event
            else:
                raise ValueError
        if await proc.wait() or final is None:
            raise CLIError("Vibe CLI failed")
        if corrected:
            LOG.info("CLI correction completed finish=%s", final["finish"])
        self.events.put(final)

    def __iter__(self):
        with self.client._lock:
            self.client._active.add(self)
        try:
            self.thread.start()
            while True:
                item = self.events.get()
                if self.cancelled.is_set():
                    raise CLIError("Vibe CLI cancelled")
                if isinstance(item, Exception):
                    raise item
                if item is None:
                    return
                yield item
        finally:
            self.cancel()
            self.thread.join()
            with self.client._lock:
                self.client._active.discard(self)


def _prepare(
    client,
    *,
    messages,
    model,
    tools=None,
    tool_choice=None,
    stream=False,
    reasoning_effort=None,
    **kwargs,
):
    try:
        req = request(messages, model, tools, tool_choice, reasoning_effort)
    except (ValueError, TypeError, KeyError):
        raise CLIError("Unsupported Vibe request") from None
    events = Job(client, req)
    fields = dict(id=events.name, created=int(time.time()), model=model)

    def responses():
        reasoning = []
        final = None
        for event in events:
            if "delta" in event:
                if stream:
                    yield ChatCompletionChunk(
                        **fields,
                        object="chat.completion.chunk",
                        choices=[
                            dict(index=0, delta=event["delta"], finish_reason=None)
                        ],
                    )
                else:
                    reasoning.append(event["delta"].get("reasoning_content", ""))
            else:
                final = event
        if not final:
            raise CLIError("Missing Vibe completion")
        usage = dict(
            prompt_tokens=final["prompt"],
            completion_tokens=final["completion"],
            total_tokens=final["prompt"] + final["completion"],
            prompt_tokens_details=dict(cached_tokens=final["cached"]),
        )
        msg = final["answer"]
        calls = msg["tool_calls"]
        finish = final["finish"]
        if stream:
            delta = (
                dict(tool_calls=[dict(index=i, **c) for i, c in enumerate(calls)])
                if calls
                else {}
            )
            yield ChatCompletionChunk(
                **fields,
                object="chat.completion.chunk",
                usage=usage,
                choices=[dict(index=0, delta=delta, finish_reason=finish)],
            )
        else:
            msg.update(role="assistant", reasoning_content="".join(reasoning) or None)
            yield ChatCompletion(
                **fields,
                object="chat.completion",
                usage=usage,
                choices=[dict(index=0, message=msg, finish_reason=finish)],
            )

    return events, responses()


def complete(client, **kwargs):
    _, responses = _prepare(client, **kwargs)
    return responses if kwargs.get("stream") else next(responses)


async def _chunks(job, responses):
    # Never advance or close a blocking iterator on the event loop. A cancelled
    # await does not stop its worker, so let it unwind before closing the iterator.
    try:
        while True:
            pending = asyncio.create_task(asyncio.to_thread(next, responses, None))
            try:
                chunk = await asyncio.shield(pending)
            except asyncio.CancelledError:
                job.cancel()
                await asyncio.gather(pending, return_exceptions=True)
                raise
            if chunk is None:
                return
            yield chunk
    finally:
        job.cancel()
        await asyncio.to_thread(responses.close)


async def async_complete(client, **kwargs):
    chunks = _chunks(*_prepare(client, **kwargs))
    if kwargs.get("stream"):
        return chunks
    try:
        return await anext(chunks)
    finally:
        await chunks.aclose()
