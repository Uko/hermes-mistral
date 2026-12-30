"""One isolated container per completion. No automatic retry or tool dispatch."""

import asyncio
import json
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
from . import CLIError
from .protocol import request


class Job:
    def __init__(self, client, req):
        self.client = client
        self.req = req
        self.events = queue.SimpleQueue()
        self.cancelled = threading.Event()
        self.name = "mistral-cli-" + uuid.uuid4().hex
        self.thread = threading.Thread(target=self.run, daemon=True)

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
        key = root / "key"
        key.touch(mode=0o600)
        key.write_text(self.client._key)
        code = root / "code"
        for src in (Path(launcher.__file__).parent, Path(__file__).parent):
            shutil.copytree(
                src,
                code / src.name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        args = launcher.docker_argv(
            project=str(code),
            sockets=str(sockets),
            credential=str(key),
            cli_name=self.name,
            **self.client.settings,
        )
        relay = FixedRelay(sockets / "inference.sock", "api.mistral.ai", 443)
        await relay.start()
        try:
            if self.cancelled.is_set():
                return
            proc = await asyncio.create_subprocess_exec(
                *args, stdin=-1, stdout=-1, stderr=-3, limit=16777216
            )
            try:
                async with asyncio.timeout(TurnTimeouts().turn):
                    task = asyncio.create_task(self.exchange(proc))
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
                if proc.returncode:
                    subprocess.run(
                        ["docker", "rm", "-f", self.name],
                        timeout=10,
                        stdout=-3,
                        stderr=-3,
                        check=False,
                    )
        finally:
            await relay.close()

    async def exchange(self, proc):
        proc.stdin.write(json.dumps(self.req).encode())
        await proc.stdin.drain()
        proc.stdin.close()
        final = None
        while line := await asyncio.wait_for(
            proc.stdout.readline(), TurnTimeouts().model_idle
        ):
            event = json.loads(line)
            if "error" in event:
                self.events.put(
                    CLIError(
                        "Vibe CLI runner: %s at %s" % (event["error"], event["lines"])
                    )
                )
            elif "delta" in event and final is None:
                self.events.put(event)
            elif "answer" in event and final is None:
                final = event
            else:
                raise ValueError
        if await proc.wait() or final is None:
            raise CLIError("Vibe CLI failed")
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


def complete(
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

    return responses() if stream else next(responses())
