# mistral-cli (experimental)

Hermes asks stock Vibe 3.2.9 for one inference at a time, not an ACP agent turn.
The provider starts a fresh app-server over stdio in a restricted Docker container.
It advertises the request's functions on an experimental agent socket; that socket
**never executes** a tool. It aborts dispatch and the provider returns validated
`post_llm` calls to Hermes. Approvals and tool execution remain outside Vibe.
Strict hooks restrict model selection, additional inference and native tool use.
There is no MCP server, automatic replay or alternate inference route.

After a single confirmed native denial before execution, the bridge may start
one corrective turn in the same session. The hook and model call must agree on
name and ID, a matching Hermes tool must be advertised, and no output text,
abort, failed socket or dispatch may have occurred. The bridge provides a name
hint, never a converted call. A second denial stops. Both turns use `maxTurns=1`
and share the original deadline. The extra inference requires an active CLI
turn and consumes one Hermes iteration; successful usage is cumulative.
Provider fallback remains entirely with Hermes.

## Install from source

Use the [ACP runtime prerequisites](../mistral-acp/README.md#prerequisites-and-setup)
including the local Docker image (no automatic pulls), Python 3.14 runtime,
Vibe 3.2.9 environment and profile-local `storage/hermes-vibe-bridge/settings.toml`.
Use the same profile's `MISTRAL_VIBE_API_KEY` or approved `mistral-api` pool.
Do not change another connector's runtime pin to test this provider. Model listing
uses the shared Mistral catalogue; inference is through Vibe. Billing is not inferred.

From the repository root, make both source folders available to the Hermes process:

```sh
export PYTHONPATH="$PWD/providers/mistral-cli:$PWD/providers/mistral-acp${PYTHONPATH:+:$PYTHONPATH}"
plugins="${HERMES_HOME:-$HOME/.hermes}/plugins/model-providers"
mkdir -p "$plugins"
test ! -e "$plugins/mistral-cli" && cp -R providers/mistral-cli/plugin/mistral-cli "$plugins/"
```

Use the matching source revision for both folders. The `vibe_bridge` library is
required; registering ACP is not. Ensure the same paths are present in the actual
service environment. After reload select `/model mistral-cli:mistral-5-0-flash`.
Remove only the CLI plugin to uninstall; do not remove settings used by ACP.

## Optional blank app-server pool

Default: disabled. For trusted Linux gateways using the same UID and local Docker,
set the following in the gateway environment:

```sh
MISTRAL_CLI_POOL_DIR=/absolute/private/host/path
MISTRAL_CLI_POOL_SIZE=1
MISTRAL_CLI_IDLE_SECONDS=3600
```

Prepare a host-only directory owned by the gateway user (0700, on the same
filesystem as the request sockets). Keep code and runtime paths immutable.
Size is the number of *idle or starting* containers (0 disables, maximum 8);
TTL starts after imports (1–86400 seconds). These limits apply separately to
CLI and ACP. Sharing a root directory does not share their containers.

A miss runs cold. After model verification the gateway can start a replacement
in the background. A spare imports stock Vibe's stdio entrypoint, lazy serving modules and
history converter, but waits before starting the server. These imports depend
on the pinned 3.2.9 package layout. It has no profile key, prompt, tools, history or inference
route. Claim links just the inference socket and transfers a private stdin frame.
The server starts with the claiming request's settings. Claimed containers are
never returned to the pool. Failure after claim does not retry the request.
Idle spares expire without a scheduler; metadata is swept on next access.

INFO logs report pool status and checkout, preload, idle and request-to-ready
milliseconds without messages or credentials. Ready time excludes inference;
preloading does not cache conversations or guarantee faster model output.

Runner integrity failures identify the failed check. A refused tool reports its
bounded identifier if available, otherwise `<unidentified>`. No tool arguments
or peer exception text are included. A denial applies to that attempted dispatch,
not to tools Hermes has already executed. A terminal CLI error still requests neither retry nor fallback.

## Contract and limits

- Flash (`mistral-5-0-flash`) accepts inline base64 images using the shared ACP
  input rules, including current and earlier user images. No remote URLs or file
  paths. Other models reject images rather than silently dropping them.
- Text requests, leading system message, structured history, complete tool batches,
  `auto`/`none` tool choice, streaming text/reasoning and final usage. After a tool
  result the shared version-specific importer resumes the real message history with
  a continuation instruction, not a flattened transcript. No command or skill prompts.
- Model and thinking come from the request; medium maps down to low. Vibe controls
  sampling and generation limits; OpenAI sampling and token overrides are not applied.
- One request per client is recommended: cancelling a client stops its active jobs.
  A cancelled or failed inference may still be billed. Do not replay partial streams.
- The socket, hook payloads and history import are version sensitive. Re-test before
  upgrading. The Docker network is disabled except for a fixed relay to api.mistral.ai;
  prompts and captures are temporary. Neither deployment nor quota routing is automatic.

## Checks

With the source paths above and a Hermes Python environment (3.11+):

```sh
cd providers/mistral-cli
python -m unittest discover -s tests -v
# Optional: two real requests using the current profile credential. May incur charges.
python live_check.py --vibe /absolute/path/to/vibe-3.2.9 --python /absolute/path/to/python-3.14.5
```

Add `--warm` to the live command to use a private test pool and check that the
second request consumes the spare and its replacement expires. This mode waits
for imports and expiry and may take several minutes.

The live check overrides the two runtime paths for this process. It supplies a
fresh random receipt locally after the first tool request and checks for that value
in the streamed continuation. It does not approve or run real host tools.

Design reference: [KlementXV/hermes-vibe-cli](https://github.com/KlementXV/hermes-vibe-cli),
MIT, revision `adc9a653f6b7e8da03351c06b1b90762cc097864`. This implementation uses
one isolated stdio process per request and shared ACP history projection, not a persistent session.
