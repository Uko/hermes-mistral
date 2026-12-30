# Mistral ACP for Hermes

**Experimental.** Provider ID: `mistral-acp`. The bridge runs Vibe over ACP and exposes the current Hermes tools over MCP. Vibe can request a tool; Hermes decides whether to run it and sends the result back. The container restricts filesystem and network access independently of the prompt.

## Prerequisites and setup

This is the Linux/Docker implementation. It is not a generic drop-in for arbitrary Vibe releases.

- Use a compatible Hermes environment (development baseline: Hermes 1.0.8-based runtime) with Python 3.11+ and `httpx`.
- The launcher expects Docker, the image named in [launcher.py](vibe_bridge/launcher.py), a Vibe **3.2.9** virtual environment with `lib/python3.14/site-packages`, and a compatible standalone Python runtime with `bin/python3.14` (development baseline: 3.14.5). The two paths below are directories, not executable files. Make sure the runtime and image match your architecture.
- The Vibe executable is unmodified. History import relies on version-specific Vibe internals. Other versions are not supported by this runner. Before ACP resumes imported history, the bridge pins the selected plugins in the isolated session using Vibe’s own plugin store. This prevents a fresh import from announcing a plugin change the user never made.

Upgrade the connector and Vibe environment as a pair. Install `mistral-vibe==3.2.9` in a new environment rather than updating the previous one in place. To roll back, restore both the previous connector and its matching environment. The runner and native catalogue reject other versions before use.

### Precompile before the read-only mount

After installing dependencies, while the new environment is still offline and writable, use the same Python that the container mounts at `/python`. Set `VIBE` and `PYTHON` to the absolute Vibe environment and standalone Python directories, respectively. Run this again after rebuilding or updating dependencies:

```sh
: "${VIBE:?set the Vibe environment directory}" "${PYTHON:?set the standalone Python directory}"
"$PYTHON/bin/python3.14" -B -m compileall -q -f -s "$VIBE" -p /vibe "$VIBE/lib/python3.14/site-packages"
```

Require a successful exit before switching environments. This writes bytecode next to the installed sources with `/vibe` as the container path. The read-only mount prevents a cold process from persisting missing caches. Do not commit `.pyc` files, precompile with a different interpreter, or make the runtime writable inside the container. Smoke-test two concurrent cold starts and time `initialize` separately from history import. Keep the previous environment for rollback.

The bridge enables the minimal harness prompt, filters the imported plugin roots through Vibe’s matching session selector and keeps the experimental target runtime off. The normal bridge tool restrictions remain in force. The packaged plugin lock used for history import must match the plugins the session loads. Do not toggle the minimal prompt in isolation.

For large outputs, prefer paged or filtered Hermes tools. When Hermes returns a persisted-output receipt, use the authorized `read_file` tool with line offset and limit on the Hermes path; do not repeat the operation.

Hermes exempts `skill_view` from both result budgets. When that tool is available and the reader name is free, the bridge exposes `acp_read_skill_result` over the same authenticated MCP connection. For skill results of at least 8 MiB of JSON-encoded UTF-8 text, the receipt contains a preview and an opaque `result_id`. Read the original result string by zero-based character `offset` and `limit` (1–8192). The reader only slices the latest oversized result in the current turn. It accepts no path, performs no filesystem operations and cannot rerun a skill. A replacement receipt, cancellation or turn closure invalidates the previous handle. This does not shrink the original Hermes transcript or make archived results available in later turns.

Other results can still encounter Vibe’s limit. Above 8 MiB of serialized tool result, Vibe can give a nested program `tool_result_too_large` with an excerpt and a path inside its disposable sandbox. That path is **not** a Hermes workspace path. This does not mean the operation failed to execute; do not repeat side effects to obtain the full output.

From `providers/mistral-acp/`, expose the package to the Python environment that runs Hermes. For a source checkout, add this directory to the Hermes process’s `PYTHONPATH` and copy `plugin/mistral-acp/` into `$HERMES_HOME/plugins/model-providers/` without overwriting an existing installation. This source path must remain available. The package also declares a Python entry point; do not register both discovery paths at once.

Create `$HERMES_HOME/storage/hermes-vibe-bridge/settings.toml` (default Hermes home: `~/.hermes`):

```toml
vibe = "/absolute/path/to/vibe-3.2.9"
python = "/absolute/path/to/python-3.14.5"
```

Configure `MISTRAL_VIBE_API_KEY` privately for the target Hermes profile. The provider can also resolve a credential from the `mistral-api` pool. Never put credentials in this repository or in the TOML file. Reload Hermes and select `mistral-acp` explicitly. Model discovery is separate from inference and billing.

## Optional single-use standby pool (Linux, local Docker)

By default the connector runs cold. To share **one blank client**, configure
these environment variables identically in the participating gateway processes:

```sh
MISTRAL_ACP_POOL_DIR=/absolute/private/host/path
MISTRAL_ACP_POOL_SIZE=1
MISTRAL_ACP_IDLE_SECONDS=3600
```

Create an empty, host-only, mode 0700 directory owned by the trusted gateway
user on the same filesystem as the turn sockets. Never mount it in an agent
workspace. Use immutable runtime paths and the same Docker daemon and UID.
The directory enables the pool; size defaults to 1 (0 disables, maximum 8),
idle timeout defaults to one hour (1–86400 seconds). Different pool directories,
bridge sources, runtime paths or idle timeouts create separate pools. Existing
spares expire on their original deadline when settings change. The size limits
idle and starting spares, not simultaneous active requests.

The pool manager can also serve a programmatic app-server via a separate
adapter. The backend, source packages and runtime form part of the slot key.
ACP and CLI therefore never claim each other's containers, even with the same
private root. ACP needs no CLI installation and only reads `MISTRAL_ACP_*`.

A miss uses the usual cold container. After successful model selection the
bridge replenishes in the background under a host file lock. No daemon or
periodic replenishment: after the idle deadline the next request starts cold.
A standby imports stock Vibe but does not start ACP or load profile data.
Checkout consumes it exclusively. Only then are the two turn-specific socket
links installed and the credential, tools, system prompt and history sent over
private stdin. The container is discarded, never reset or returned. Requests
that encounter a busy lock, unavailable pool or unfinished spare start cold;
a failure after handoff is not silently replayed. Idle containers self-expire;
stale slot metadata is cleaned on subsequent access to that pool. Use ordinary
disk for the private directory, not a RAM disk.

The INFO session exit record includes the transport PID, pool outcome, checkout,
staging, history import, ACP initialize, session load, agent/model selection,
setup, prompt, first token, cleanup and total transport lifetime when available.
Warm sessions additionally report preload and idle time. Times are milliseconds;
phases overlap (checkout is part of staging, import includes runner startup).
`failed_phase` identifies a failed setup step without logging its payload.

## ACP turn behavior

- At the iteration limit the bridge recognizes Hermes's exact final user nudge (`session_rules.turns.MAX_ITERATIONS_SUMMARY_REQUEST`), not a phrase anywhere in history. Relay metadata is not required. This signal can only restrict tools: pasting the same instruction verbatim also requests a text-only response. A parked call needs a matching recorded result and a valid handoff. The bridge closes the old loop without resuming it, imports the supplied history into a fresh session on the same model with no Hermes tools and the native deny-all policy, and retains the original turn deadline. Recheck the nudge and message shape on Hermes upgrades.

- The bridge reads `thinking` choices after model selection. It requests the nearest advertised level at or below the mapped effort (`minimal` → `low`, `xhigh`/`ultra`/`persistent` → `max`). If choices are absent, only the known Mistral 5 Flash/Nano aliases have a fallback (`low`, `high`, `max`). An explicit effort requires a safe match and confirmation before prompting. Unset, disabled or `none` leaves Vibe's default unchanged.
- After leading whitespace, `/` and `$` followed by a letter or underscore are reserved for Vibe commands and skills. Start with explanatory text to discuss a path or invocation literally. The bridge does not rewrite prompts.
- Cancelling a turn sends a best-effort ACP `session/cancel` for outstanding prompts before closing the transport. Ordinary request cleanup does not interrupt a parked tool call.

## Recovery and diagnostics

The registered provider reports `acp_failure` to Hermes. `setup_transport`
(a disconnect or stall before prompting) permits retry and fallback. Other
setup failures allow a switch without retry.

- `MISTRAL_ACP_STRICT=false` (default): like main, offer a failed prompt to
  Hermes for same-route retry, not an immediate provider switch. This includes
  RPC failures, blank or incomplete responses, lost connections and **uncertain
  tool outcomes**, even with incomplete history. A retry uses a fresh session
  and the history supplied by Hermes. **An action may run twice** if it already
  took effect. A retry does not mean the previous attempt was safe or successful.
- `true`: permit fallback without retry for internal RPC errors (`-32603`),
  token/turn limits, blank responses and strict anomalies only with complete
  matching history and no unsafe outcome. Uncertain outcomes stay blocked.

Neither mode retries explicit cancellation, rejected prompts or a busy or
interrupted tool broker. Tool permissions and execution remain with Hermes.
No classification
requests credential rotation. Check side effects before resubmitting. These
hints require Hermes's provider classification hook. Prompt worker errors
report bounded categories, numeric RPC codes when available and a completed
tool count, not arbitrary peer messages or exception text.

The completion client raises on failure (including streaming requests); it
never turns an empty answer into a successful stop. Hermes owns fallback and
user-facing error handling.

### Strictness (ACP only)

Set `MISTRAL_ACP_STRICT` in the Hermes process environment. Accepted values
are `true` and `false` (default); invalid values fail session setup.

- `false`: accept a completed, nonblank answer after one empty failed
  update repeating a confirmed denial. `true` rejects that duplicate update.
- Both modes keep a completed, nonblank answer after a failed bare lookup
  or a terminal, coded failure of a catalogued `skill` or `read_file` lookup
  with matching effect metadata. Both warn with `outcome=lookup_recovered`.
  This does not retry the lookup or excuse
  other failures in the same turn. A bare lookup is a single already-failed
  `tool_call` with a nested error code and a generic `tool` effect. Its name must match an advertised bridge
  tool, not a native name or the enabled `hermes_` route. This does not
  permit an in-progress call, an ambiguous update, or replay of a command.
- Both modes use the discovered native catalogue. A single initial failed
  call with a nested `invalid_tool_call` or `capability_unavailable` refusal
  for a catalogued native tool is recoverable before dispatch. The same
  error after an in-progress event is not proof of non-execution.
- A failed name outside both the Vibe catalogue and the advertised Hermes
  tools (including their MCP aliases) stops the turn without retry or
  fallback. The host message identifies the tool; unsafe identifiers are
  redacted and raw arguments and error text are never included.
- Both modes recognise ordinary denials and Vibe 3.2.9's `unknown_skill` and
  `invalid_arguments` pre-read skill failures. Neither enables native tools,
  accepts confirmed native execution, or treats a failed shell/write, missing
  identity or unresolved in-flight effect as safe. Strictness is independent
  of logging and does not change the API connector.

An MCP cancellation withdraws Vibe's request, not Hermes's permission to
finish an operation it already owns. Before handoff the bridge discards the
call. After handoff it seals the old broker and discards queued siblings
that never reached Hermes. A matching result can resume in a fresh session
only after safe peer retirement. A coded, terminal native web search miss
and a missing shell binding rejected before dispatch do not block retirement.
A reconciled strict denial echo permits fallback after result verification,
not another attempt on the same peer. Unconfirmed effects block continuation
without turning the peer withdrawal into a host interrupt. A real host stop
or deadline still wins.

Neither the peer's reason string nor elapsed time authorizes recovery.
`peer_wait=detached` logs elapsed time for diagnosis; `action=reimport_result`
marks continuation after the old session's `PromptCancelled`.

On a resumed turn, calls submitted before the first new tool result are
checked against the imported batch. An immediate duplicate is blocked before
dispatch and handed to Hermes for fallback, not a retry, in either mode.
After new work, the same call can be intentional (for example, rebuilding
following an edit). Cancellation or an outstanding dispatched call still
prevents this handoff.

### Diagnosing `unsafe_tool`

Set `MISTRAL_ACP_LOG_LEVEL=DEBUG` in the Hermes process environment before
startup for bounded per-call diagnostics. The `vibe_bridge.acp_session`
logger otherwise inherits the host level; `WARNING` gives a short failure
summary, `INFO` adds timings, and `ERROR` or `CRITICAL` suppress warnings.
For reporting, count `ACP prompt outcome=*_recovered` warnings as responses
kept after an anomaly (lookup, skill preflight, denial or denial echo).
`ACP recovery action=retry_allowed` is a separate failed-attempt warning,
not confirmation of a retry or final delivery. `duplicate_risk=true` flags
uncertain effects. Do not count the associated ACP diagnostic as another
failed request; check Hermes's final outcome separately.
A DEBUG connector also writes bounded traces to the profile's
`storage/hermes-vibe-bridge/diagnostics/acp-trace-*.log` (private files,
latest 100). This works with INFO host handlers; it does not lower their
threshold or change the separate stderr diagnostics.
Logging never enables retry or changes the completion result.

Check the profile's `agent.log` for `ACP unsafe_tool`. At DEBUG a blocked prompt logs
counts by final state (`executed`, `native` for unfinished, `unknown`), the
number of distinct calls with a confirmed denial at any point, and one example
per blocked state. `denial_then_failed_without_output` means an earlier
`tool_denied` was followed by another failed update with no raw output.
This is an event sequence, not evidence that a disabled tool ran. A confirmed
denial by itself is allowed.

Search the private files for the `trace=` value from the `agent.log` summary.
`site=` lists bridge transport functions and line numbers, outermost first.
RPC failures include the numeric code and outcome. Each `call=` line groups
one call's events; sort by `#` for wire order across calls. `ms` is elapsed
since prompt start. Read `before>after` as monitor states, not execution proof.
`permission_refused` records a client refusal, distinct from Vibe reporting
`tool_denied`. `route` matches the event against the configured catalogues;
`missing` means the update omitted the name, not that the call was unnamed.
Output shape and recognised codes are recorded, not messages, payloads, raw
IDs, unregistered names or exception text. Invalid IDs share one bucket.
The first 64 calls retain their first two and latest six events; `dropped`
counts omitted events. Clean prompts discard the trace; tolerated anomalies retain it at DEBUG. The PID and
prompt sequence are local to the logging process.

Session INFO logs report exit status and monotonic milliseconds: `setup_ms`
(from process launch), `prompt_ms` (including tool waits), `ttft_ms` (first
nonempty ACP answer text, not user delivery; null if absent) and `cleanup_ms`.
Profile-local `storage/hermes-vibe-bridge/diagnostics/` retains only classified
stderr metadata, never raw output. The first 240 and last 16 events are kept;
the tail flushes at EOF. Existing file retention runs on the next diagnostic write.

The launcher owns a private process group. The container runner closes client
stdin at host EOF, then escalates to TERM and KILL if needed. On the next turn
in the same scratch location, the bridge removes unlocked, marked private turn
directories for this profile, including credential and context staging. This
is not a Docker-wide cleanup job and does not sweep legacy unmarked files.

## Testing

Run from this directory with the Hermes source on `PYTHONPATH` or installed in the active interpreter. Use an isolated test home and synthetic credentials. For a focused, non-billable check:

```sh
python -B -m unittest discover -s tests -p 'test_mistral5_reasoning.py' -v
```

Docker tests are opt-in with `VIBE_DOCKER_TESTS=1`, `VIBE_TEST_VENV` and `VIBE_TEST_PYTHON` pointing to the runtime directories above. The native catalog integration check uses `VIBE_TEST_ROOT` containing `runtime/vibe-3.2.9/` and `runtime/python-3.14.5/`. Review individual integration probes before running them. Offline tests do not establish live entitlement, billing, or compatibility with every Hermes release.

For opt-in paid checks, use the repository [paired connector checks](../../checks/).
Set `MISTRAL_ACP_STRICT=true` to test strict handling without fallback.
