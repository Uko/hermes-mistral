# Paired connector checks

Run from the repository root. Start with the free plan:

```sh
python checks/live_checks.py
```

This prints six `DRY` rows without loading either client. It is **not** a pass.
ACP requests the ID Vibe confirms (`mistral-5-0-flash`); API requests the
catalogue name (`mistral-5-flash`). These are test settings, not a
change to the model used by either connector in normal operation.

## Offline regression tests

Use a Hermes Python environment. The tests exercise both client factories with
local substitutes for the model transports. They require neither a live key nor
Docker and must not send inference requests.

```sh
python -m unittest discover -s checks -p 'test_*.py' -v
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

The paired checks join visible text parts in order before comparing the full
answer, including for streamed responses. Require `PASS` for each case and route.
A nonzero exit means at least
one check failed or the invocation was invalid. The runner reports a mismatch
category or exception class instead of dumping response bodies. A mismatch is
an observation, not proof of a connector defect: the model may also have failed
to follow the protocol. Compare both routes and isolate the failing case.

For a new regression, reduce it to a synthetic fixture with an objectively
checkable result. Reproduce it offline first, then exercise the same case on
both clients with explicit billing approval before deployment. Never commit
real prompts, account details, logs or host-specific configuration. These
checks test the connector boundary, not gateway fallback or model quality.

## Recovery across connector and stock Vibe versions

`python checks/recovery_checks.py` prints the free plan. Inference requires
`--billable`, one `--route` and one `--case`. Each line below is a separate
**paid** check. No scheduled runs. The existing paired suite does not run these.

```sh
python checks/recovery_checks.py --route mistral-acp --case skill --billable
python checks/recovery_checks.py --route mistral-acp --case terminal --billable
python checks/recovery_checks.py --route mistral-acp --case controlled --billable
python checks/recovery_checks.py --route mistral-api --case skill --billable
python checks/recovery_checks.py --route mistral-api --case terminal --billable
```

- **ACP skill**: request a native skill, then retrieve a fresh diagnostic code
  through `skill_view`. **ACP terminal**: ask for an unprefixed `terminal`
  lookup, then use the registered route. These are observations, not forced
  failures. A direct successful lookup without the initial failure is inconclusive.
- **ACP controlled**: supply three synthetic failed bare terminal events to
  the connector's session tracker before the first real prompt. This tests the
  effect on a real completion, not the frequency of such events. Only here the
  harness allows one same-route retry if the installed Hermes classifier permits
  it. Reuse the tool result, never repeat a successful lookup. No provider
  fallback. `RECOVERED_RETRY` is not first-attempt success.
- **API skill / terminal**: the API has no Vibe events. Instead return a
  synthetic lookup failure on the first valid call, then the code on retry.
  Only in-memory fixture responses are provided; no command is dispatched.

ACP permits up to two client calls per attempt; API up to three total.
Client calls are not token or cost ceilings. The harness sets ACP strict mode
false. `raw` classifies the completed ACP text before validation; `returned`
classifies visible response text. `exact` and `with_text` require the fresh
code, not just nonempty prose. `DROPPED_ANSWER` means a correct code was seen
before validation but no answer came back. Exit 0: verified answer (or dry
plan); 2: `NOT_EXERCISED`, not a pass; 1: failure. Inspect per-attempt states,
retry and fallback eligibility, and distinguish protocol errors from bad answers.

For comparisons, use a fresh process per invocation. Add `--checkout PATH`
pointing at a trusted candidate repository root to use its providers with this
runner. Record the checkout SHA, stock Vibe version, Hermes version, route and
model with each result. Compare the same cases and change one dependency at a
time. For a Nano control use `--model mistral-5-0-nano` on ACP or
`--model mistral-5-nano` on API.
Use a separate test profile with the candidate stock client configured. The
runner does not install or modify Vibe or bypass version checks. Its ACP test
subclass depends on private connector session methods: verify the observer on
upgrades. Never interpret missing events as proof that a regression is fixed.
