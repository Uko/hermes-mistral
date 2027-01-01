"""Disposable container. No MCP, host tool implementation or shell callback."""

import asyncio
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import signal
from vibe_bridge.fixed_relay import LocalRelay
from vibe_bridge.policy import checked_policy
from vibe_bridge.tool_identity import tool_call_identity
from .protocol import ResultRejected, alias, result

ROOT = Path("/tmp")
HOME = ROOT / "vibe"
WORK = ROOT / "work"
VERSION = "3.2.9"


def emit(**fields):
    print(json.dumps(fields), flush=True)


def configure(req):
    for path in (HOME / "agents", HOME / "prompts"):
        path.mkdir(mode=0o700)
    (ROOT / "request").write_text(json.dumps(req))
    (HOME / "prompts/hermes.md").write_text(req["system"])
    (HOME / "agents/hermes.toml").write_text('system_prompt_id = "hermes"\n')
    cfg = checked_policy(VERSION)
    cfg.update(
        enabled_tools=["__no_native_tools__"],
        disabled_tools=["ask_user_question", "cron"],
        enable_update_checks=False,
        enable_auto_update=False,
        enable_telemetry=False,
        active_model=req["model"],
    )
    model = dict(name=req["model"], alias=req["model"], provider="mistral")
    if req.get("images"):
        model["supports_images"] = True
    if req["thinking"]:
        model["thinking"] = req["thinking"]

    def toml(values):
        return "".join(f"{k} = {json.dumps(v)}\n" for k, v in values.items())

    (HOME / "config.toml").write_text(toml(cfg) + "[[models]]\n" + toml(model))
    cmd = "/python/bin/python3.14 -I /project/mistral_cli/hook.py"
    (HOME / "hooks.toml").write_text(
        "".join(
            "[[hooks]]\n"
            + toml(
                dict(
                    name="guard-" + kind,
                    type=kind,
                    command=cmd,
                    strict=True,
                    timeout=30,
                )
            )
            for kind in ("pre_llm", "post_llm", "pre_tool")
        )
    )


ABORT_MESSAGE = "Return control to Hermes"


def validate_dispatch(turn, aborted, calls, dispatches):
    """The hook and direct socket must attest to the same complete batch."""
    if turn["status"] != "completed" or turn.get("error") is not None:
        raise Rejected("turn_failed")
    if not calls:
        if aborted or dispatches:
            raise Rejected("extra_dispatch")
        return
    if not aborted or turn.get("stopReason") != "limit" or turn.get("budgetStopReason"):
        raise Rejected("bad_handoff")
    expected = {
        c["id"]: tool_call_identity(
            "hermes." + alias(c["function"]["name"]), c["function"]["arguments"]
        )
        for c in calls
    }
    for item in dispatches:
        if not isinstance(item["input"], dict) or expected.pop(
            item["toolCallId"], None
        ) != tool_call_identity(item["name"], item["input"]):
            raise Rejected("dispatch_mismatch")
    if expected:
        raise Rejected("missing_dispatch")


class Socket:
    def __init__(self, req):
        self.req = req
        self.ready = False
        self.failed = False
        self.calls = []

    async def serve(self, reader, writer):
        try:
            msg = json.loads(await reader.readline())
            method, params = msg["method"], msg["params"]
            reply = dict(jsonrpc="2.0", id=msg["id"])
            if (
                method == "agent/initialize"
                and not self.ready
                and params["protocolVersion"] == 2
                and params["vibeVersion"] == VERSION
            ):
                self.ready = True
                reply["result"] = dict(protocolVersion=2, tools=self.req["tools"])
            else:
                if (
                    self.ready
                    and method == "tools/call"
                    and params["name"] in {"hermes." + key for key in self.req["names"]}
                ):
                    self.calls.append(params)
                else:
                    self.failed = True
                    if method == "tools/call":
                        from .hook import safe_name

                        self.failed_tool = safe_name(params.get("name"))
                reply["error"] = dict(code=-32002, message=ABORT_MESSAGE)
            writer.write((json.dumps(reply) + "\n").encode())
            await writer.drain()
        except Exception:
            self.failed = True
        finally:
            writer.close()


class Rejected(ValueError):
    def __init__(self, reason, tool=None):
        self.reason = reason
        self.tool = tool
        super().__init__(reason)


# Guidance only. Never convert native arguments into a Hermes call.
NATIVE_HINTS = {
    "file_system.read_file": "read_file",
    "file_system.write_file": "write_file",
    "file_system.edit": "patch",
    "file_system.bash": "terminal",
}


def correction_target(root, req, session, sock, capture):
    done = session.done
    calls = capture.get("tool_calls")
    if (
        session.aborted
        or session.text
        or sock.failed
        or sock.calls
        or not sock.ready
        or done.get("status") != "completed"
        or done.get("error") is not None
        or done.get("stopReason") != "limit"
        or done.get("budgetStopReason")
        or capture.get("response_text")
        or not isinstance(calls, list)
        or len(calls) != 1
        or not isinstance(calls[0], dict)
        or (root / "multiple").exists()
        or not (root / "pre_llm").exists()
        or not (root / "denied_id").exists()
    ):
        return None
    item = calls[0]
    name = (root / "denied").read_text()
    target = NATIVE_HINTS.get(name)
    cid = item.get("tool_call_id")
    args = item.get("tool_input")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, RecursionError):
            return None
    if (
        target
        and req["names"].get(alias(target)) == target
        and item.get("tool_name") == name
        and isinstance(args, dict)
        and isinstance(cid, str)
        and cid.strip()
        and cid == json.loads((root / "denied_id").read_text())
    ):
        return alias(target)
    return None


def check_turn(done, turn, sock, suffix=""):
    if done["id"] != turn["turn"]["id"]:
        raise Rejected("turn_mismatch")
    denied = ROOT / ("denied" + suffix)
    if denied.exists():
        from .hook import safe_name

        raise Rejected("tool_denied", safe_name(denied.read_text()))
    if sock.failed:
        raise Rejected("socket_failed", getattr(sock, "failed_tool", None))
    if not (ROOT / ("pre_llm" + suffix)).exists():
        raise Rejected("missing_pre_llm")


def failure_event(exc):
    import traceback

    lines = [
        f.lineno
        for f in traceback.extract_tb(exc.__traceback__)
        if f.filename == __file__
    ]
    event = dict(error=type(exc).__name__, lines=lines[-8:])
    if isinstance(exc, (Rejected, ResultRejected)):
        event.update(reason=exc.reason, tool=exc.tool)
    return event


class Session:
    def __init__(self, proc):
        self.proc = proc
        self.seq = 0
        self.kinds = {}
        self.text = ""
        self.done = None
        self.aborted = False

    async def rpc(self, method, **params):
        self.seq += 1
        message = dict(jsonrpc="2.0", method=method, params=params)
        if method != "initialized":
            message["id"] = self.seq
        self.proc.stdin.write((json.dumps(message) + "\n").encode())
        await self.proc.stdin.drain()
        if method != "initialized":
            while True:
                msg = await self.read()
                if msg.get("id") == self.seq:
                    return msg["result"]

    async def read(self):
        msg = json.loads(await self.proc.stdout.readline())
        method, p = msg.get("method"), msg.get("params", {})
        if method == "turn/completed":
            self.done = p["turn"]
        elif method == "agentSocket/aborted":
            if p.get("message") != ABORT_MESSAGE:
                raise Rejected("unexpected_abort")
            self.aborted = True
        elif method == "history/entryAdded":
            e = p["entry"]
            if e["type"] == "message" and e["role"] == "assistant":
                self.kinds[e["id"]] = "content"
                self.delta("content", "".join(c.get("text", "") for c in e["content"]))
            elif e["type"] == "reasoning":
                self.kinds[e["id"]] = "reasoning_content"
                self.delta("reasoning_content", e.get("text"))
        elif method == "history/entryUpdated":
            kind = self.kinds.get(p["entryId"])
            for op in p["patch"]:
                if (
                    kind
                    and op["op"] == "append"
                    and op["path"]
                    == ("/content/0/text" if kind == "content" else "/text")
                ):
                    self.delta(kind, op["value"])
        return msg

    def delta(self, kind, value):
        if value:
            if kind == "content":
                self.text += value
            emit(delta={kind: value})

    async def drive(self, req, sock, sid, timings):
        hello = await self.rpc(
            "initialize",
            clientInfo=dict(name="mistral-cli", version="1", entrypoint="programmatic"),
            capabilities=dict(callbackKinds=[]),
        )
        if hello["serverInfo"]["version"] != VERSION:
            raise Rejected("server_version")
        await self.rpc("initialized")
        options = dict(
            agent="hermes",
            cwd=str(WORK),
            enabledTools=["__no_native_tools__"],
            disabledTools=["ask_user_question", "cron"],
            maxTurns=1,
            headless=True,
        )
        extra = dict(sessionId=sid) if sid else {}
        opened = await self.rpc(
            "session/resume" if sid else "session/start",
            agentConfig=options,
            historyLimit=1,
            **extra,
        )
        actual = opened["state"]["session"]["id"]
        if sid and sid != actual:
            raise Rejected("session_id")
        await self.rpc("session/ready/wait", sessionId=actual, integrations=True)
        config = (await self.rpc("config/effective/read", sessionId=actual))["config"]
        if (
            not sock.ready
            or sock.failed
            or config.get("active_model") != req["model"]
            or (
                req["thinking"]
                and config["models"][req["model"]]["thinking"] != req["thinking"]
            )
        ):
            raise Rejected("configuration")
        emit(ready=True, **timings)
        turn = await self.rpc(
            "turn/start",
            sessionId=actual,
            message=req["prompt"],
        )
        while self.done is None:
            await self.read()
        stats = (await self.rpc("runtime/read", sessionId=actual))["runtime"]["stats"]
        suffix = ""
        try:
            check_turn(self.done, turn, sock)
        except Rejected as exc:
            if exc.reason != "tool_denied" or not (ROOT / "post_llm").exists():
                raise
            target = correction_target(
                ROOT, req, self, sock, json.loads((ROOT / "post_llm").read_text())
            )
            if not target:
                raise
            emit(correction=exc.tool)
            if sys.stdin.buffer.readline() != b"yes\n":
                raise
            # A new one-inference turn in the same session retains the denial
            # and all prior results. Do not reset socket or cancellation state.
            previous = self.done["id"]
            self.done = None
            suffix = "2"
            (ROOT / "correcting").touch(exist_ok=False)
            turn = await self.rpc(
                "turn/start",
                sessionId=actual,
                message=[
                    dict(
                        type="text",
                        text=f"Native tool denied before execution. Use {target} directly if still needed, or answer. Do not repeat completed work.",
                    )
                ],
            )
            while self.done is None:
                await self.read()
            stats = (await self.rpc("runtime/read", sessionId=actual))["runtime"][
                "stats"
            ]
            check_turn(self.done, turn, sock, suffix)
            if previous == self.done["id"]:
                raise Rejected("turn_mismatch")
        answer = result(req, json.loads((ROOT / ("post_llm" + suffix)).read_text()))
        calls = answer["tool_calls"]
        validate_dispatch(self.done, self.aborted, calls, sock.calls)
        text = answer["content"] or ""
        if not text.startswith(self.text):
            raise Rejected("text_mismatch")
        self.delta("content", text[len(self.text) :])
        await self.rpc("session/stop", sessionId=actual)
        finish = "tool_calls" if calls else "stop"
        if self.done.get("stopReason") == "length" or self.done.get("budgetStopReason"):
            if calls:
                raise Rejected("length_tools")
            finish = "length"
        emit(
            answer=answer,
            finish=finish,
            prompt=stats["sessionPromptTokens"],
            completion=stats["sessionCompletionTokens"],
            cached=stats.get("sessionCachedTokens") or 0,
        )


def take_credential(req, warm):
    raw = req.pop("credential") if warm else Path("/credential").read_text()
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Missing Vibe credential")
    return raw.strip()


async def main():
    os.umask(0o077)
    if importlib.metadata.version("mistral-vibe") != VERSION:
        raise Rejected("package_version")
    for directory in (WORK, ROOT / "home", HOME):
        directory.mkdir(mode=0o700)
    path = HOME / "agent.sock"
    warm = len(sys.argv) == 3 and sys.argv[1] == "standby"
    timings = {}
    control = None
    if warm:
        from vibe_bridge.standby import receive

        # PID 1 ignores the default SIGALRM action. Like ACP, exit even when
        # the event loop is blocked waiting for a child or credential frame.
        signal.signal(signal.SIGALRM, lambda *_: os._exit(124))
        signal.alarm(90)
        started = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "mistral_cli.preload",
            "--agent-socket",
            str(path),
            cwd=WORK,
            env=dict(os.environ, NO_PROXY="*"),
            stdin=-1,
            stdout=-1,
            stderr=-3,
            limit=16777216,
        )
        # Prepare the history converter concurrently with the app-server.
        # The actual import of conversation data remains below the claim.
        import vibe_bridge.vibe_import  # noqa: F401
        import vibe.core.session.session_interop  # noqa: F401
        import mistralai_vibe_local_harness.vibe  # noqa: F401

        if await proc.stdout.readline() != b"ready\n":
            raise RuntimeError("preload failed")
        ready = time.monotonic()
        signal.alarm(0)
        control = receive(int(sys.argv[2]))
        # The host may vanish between checkout and handoff. Bound orphan life.
        signal.alarm(90)
        timings = dict(
            preload_ms=round((ready - started) * 1000),
            idle_ms=round((time.monotonic() - ready) * 1000),
        )
    req = json.loads(sys.stdin.buffer.readline())
    credential = take_credential(req, warm)
    configure(req)
    sid = None
    if req["history"]:
        from vibe_bridge.vibe_import import import_history
        from vibe.core.config.models import SessionLoggingConfig
        import secrets

        sid = await import_history(
            req["history"],
            source_session_id=secrets.token_hex(16),
            cwd=str(WORK),
            save_dir=SessionLoggingConfig().save_dir,
        )
    relay = LocalRelay("/sockets/inference.sock", port=443)
    await relay.start()
    sock = Socket(req)
    async with await asyncio.start_unix_server(sock.serve, path, limit=8388608):
        path.chmod(0o600)
        if warm:
            proc.stdin.write((json.dumps(credential) + "\n").encode())
            await proc.stdin.drain()
            from vibe_bridge.timeout_policy import TurnTimeouts

            signal.alarm(int(TurnTimeouts().turn))
        else:
            env = dict(
                os.environ,
                MISTRAL_API_KEY=credential,
                NO_PROXY="*",
            )
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                "from vibe.app_server.stdio import main; main()",
                "--agent-socket",
                str(path),
                cwd=WORK,
                env=env,
                stdin=-1,
                stdout=-1,
                stderr=-3,
                limit=16777216,
            )
        try:
            await Session(proc).drive(req, sock, sid, timings)
        finally:
            if proc.returncode is None:
                proc.kill()
            await proc.wait()
            await relay.close()
    if control is not None:
        control.sendall(b"0")
        control.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        emit(**failure_event(exc))
        sys.exit(1)
