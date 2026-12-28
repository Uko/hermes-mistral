# Hermes Mistral

Two independent community connectors for [Hermes Agent](https://github.com/NousResearch/hermes-agent). Choose how Hermes reaches Mistral:

- **[Mistral API](providers/mistral-api/)** (`mistral-api`) sends Chat Completions requests directly to Mistral. No Vibe executable or Docker required.
- **[Mistral ACP](providers/mistral-acp/)** (`mistral-acp`, experimental) runs the official Vibe client over ACP in a restricted Docker container. Hermes handles tool approvals and execution.

The directory names describe the two routes. The provider IDs in parentheses are the actual values to use in Hermes. Existing configurations must be updated to the new IDs. Installing one connector does not install the other.

## Direct API quick start

From this repository's root, with Hermes already installed:

```sh
python3 providers/mistral-api/install.py --home "${HERMES_HOME:-$HOME/.hermes}"
```

See the [API guide](providers/mistral-api/README.md) for login, Windows, updates and removal. If you used the upstream checkout, `install.py` and `run_tests.py` have moved under `providers/mistral-api/`.

For the Vibe route, read the [ACP prerequisites and setup](providers/mistral-acp/README.md) first. This is a source distribution, not a single root-level Hermes plugin.

## Reasoning and billing

For Mistral 5 Flash and Nano both connectors translate Hermes effort to `low`, `high` or `max`. `medium` maps to `low`; `xhigh` maps to `max`. An unspecified or disabled setting leaves the model default in place, not necessarily reasoning off.

The two routes can have different billing and availability. Neither a listed model nor use of the Vibe client guarantees subscription coverage. Check your account terms before live testing.

## Development

Run tests in the respective provider directory using a Hermes Python environment. For the API connector use `python run_tests.py`; for ACP see its [test instructions](providers/mistral-acp/README.md#testing).

See [paired connector checks](checks/) for offline regression tests and optional, explicitly billable comparisons of both routes before deployment.

## Credits

The direct connector builds on [nebneo/hermes-mistral-vibe](https://github.com/nebneo/hermes-mistral-vibe) v1.3.0 and [jobiniahclaw’s account usage contribution](https://github.com/nebneo/hermes-mistral-vibe/pull/7). The ACP bridge is a separate implementation. This project is unofficial and not endorsed by Mistral AI or Nous Research. See [LICENSE](LICENSE).
