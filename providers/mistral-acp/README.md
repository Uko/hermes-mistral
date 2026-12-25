# Mistral ACP for Hermes

**Experimental.** Provider ID: `mistral-vibe-bridge`. The bridge runs Vibe over ACP and exposes the current Hermes tools over MCP. Vibe can request a tool; Hermes decides whether to run it and sends the result back. The container restricts filesystem and network access independently of the prompt.

## Prerequisites and setup

This is the Linux/Docker implementation. It is not a generic drop-in for arbitrary Vibe releases.

- Use a compatible Hermes environment (development baseline: Hermes 1.0.8-based runtime) with Python 3.11+ and `httpx`.
- The launcher expects Docker, the image named in [launcher.py](vibe_bridge/launcher.py), a Vibe **3.2.7** virtual environment with `lib/python3.14/site-packages`, and a compatible standalone Python runtime with `bin/python3.14` (development baseline: 3.14.5). The two paths below are directories, not executable files. Make sure the runtime and image match your architecture.
- The Vibe executable is unmodified. History import relies on version-specific Vibe internals. Other versions are not supported by this runner.

From `providers/mistral-acp/`, expose the package to the Python environment that runs Hermes. For a source checkout, add this directory to the Hermes process’s `PYTHONPATH` and copy `plugin/mistral-vibe-bridge/` into `$HERMES_HOME/plugins/model-providers/` without overwriting an existing installation. This source path must remain available. The package also declares a Python entry point; do not register both discovery paths at once.

Create `$HERMES_HOME/storage/hermes-vibe-bridge/settings.toml` (default Hermes home: `~/.hermes`):

```toml
vibe = "/absolute/path/to/vibe-3.2.7"
python = "/absolute/path/to/python-3.14.5"
```

Configure `MISTRAL_VIBE_API_KEY` privately for the target Hermes profile. The provider can also resolve a credential from the existing `mistral-vibe` pool. Never put credentials in this repository or in the TOML file. Reload Hermes and select `mistral-vibe-bridge` explicitly. Model discovery is separate from inference and billing.

## Testing

Run from this directory with the Hermes source on `PYTHONPATH` or installed in the active interpreter. Use an isolated test home and synthetic credentials. For a focused, non-billable check:

```sh
python -B -m unittest discover -s tests -p 'test_mistral5_reasoning.py' -v
```

Docker tests are opt-in with `VIBE_DOCKER_TESTS=1`, `VIBE_TEST_VENV` and `VIBE_TEST_PYTHON` pointing to the runtime directories above. The native catalog integration check uses `VIBE_TEST_ROOT` containing `runtime/vibe-3.2.7/` and `runtime/python-3.14.5/`. Review individual integration probes before running them. Offline tests do not establish live entitlement, billing, or compatibility with every Hermes release.
