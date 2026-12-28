# Paired connector checks

Run from the repository root. Start with the free plan:

```sh
python checks/live_checks.py
```

This prints six `DRY` rows without loading either client. It is **not** a pass.
Both routes request `mistral-5-nano` by default. This is a test setting, not a
change to the model used by either connector in normal operation.

## Offline regression tests

Use a Hermes Python environment. The tests exercise both client factories with
local substitutes for the model transports. They require neither a live key nor
Docker and must not send inference requests.

```sh
python -m unittest discover -s checks -p 'test_live_checks.py' -v
```

## Live checks cost money

Use a dedicated test profile configured for [Mistral API](../providers/mistral-api/)
and [Mistral ACP](../providers/mistral-acp/), including the stock Vibe runtime
and Docker for ACP. Use the connectors' existing authentication mechanisms;
do not put credentials in commands or fixtures. Run in a fresh process from
the checkout you intend to test. No gateway or deployment is required.

```sh
# Start with one case on both routes
python checks/live_checks.py --billable --case history

# All cases on both routes
python checks/live_checks.py --billable
```

`--billable` explicitly authorises paid requests. Do not add it to CI or a
schedule. `--case` accepts `history`, `recovery` or `chain`. If your provider
catalogues differ, use `--acp-model ID` and/or `--api-model ID`. The runner
never selects a substitute or sends one connector's failure to the other.
It continues after failures, so remaining cases can still incur charges.

- **History:** stream back a generated ID from an earlier message (1 client call per route).
- **Recovery:** follow three lookup keys, including a missing record with a next key (up to 4 calls).
- **Chain:** follow ten dependent keys and return the final value (up to 11 calls).

These bounds count client calls, **not** inference requests, tokens or cost.
Vibe can perform multiple model steps in a single call. Each pair shares the
same freshly generated data. The runner implements only an in-memory lookup;
it does not dispatch model-supplied commands or load conversation history.

## Interpreting and extending the checks

Require `PASS` for each requested route and case. A nonzero exit means at least
one check failed or the invocation was invalid. The runner reports a mismatch
category or exception class instead of dumping response bodies. A mismatch is
an observation, not proof of a connector defect: the model may also have failed
to follow the protocol. Compare both routes and isolate the failing case.

For a new regression, reduce it to a synthetic fixture with an objectively
checkable result. Reproduce it offline first, then exercise the same case on
both clients with explicit billing approval before deployment. Never commit
real prompts, account details, logs or host-specific configuration. These
checks test the connector boundary, not gateway fallback or model quality.
