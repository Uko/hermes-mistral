# mistral-cli (experimental)

Hermes asks stock Vibe 3.2.9 for one inference at a time, not an ACP agent turn.
The provider starts a fresh app-server over stdio in a restricted Docker container.
It advertises the request's functions on an experimental agent socket; that socket
**never executes** a tool. It aborts dispatch and the provider returns validated
`post_llm` calls to Hermes. Approvals and tool execution remain outside Vibe.
Strict hooks restrict model selection, additional inference and native tool use.
There is no warm pool, MCP server, automatic replay or alternate inference route.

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

## Contract and limits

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

The live check overrides only the two runtime paths for this process. It supplies a
fresh random receipt locally after the first tool request and checks for that value
in the streamed continuation. It does not approve or run real host tools.

Design reference: [KlementXV/hermes-vibe-cli](https://github.com/KlementXV/hermes-vibe-cli),
MIT, revision `adc9a653f6b7e8da03351c06b1b90762cc097864`. This implementation uses
one isolated stdio process and shared ACP history projection rather than a shared pool.
