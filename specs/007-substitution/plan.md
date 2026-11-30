# Implementation Plan: Substitution Metric

**Branch**: `feat/substitution` | **Date**: 2026-11-30 | **Spec**: `specs/007-substitution/spec.md`

## Summary

One `Gaussia` subclass, `Substitution`, that compares the parameters an approval system recorded with the
parameters the call executed, for the parameters the policy declares as material. Deterministic. The typed
normalizers land in a shared module because the misleading approval request metric uses the same ones.

## Technical Context

**Language/Version**: Python 3.11+. **Dependencies**: none new (`decimal`, `datetime` from the standard
library). **Testing**: `uv run pytest`, hand-written expected values from the paper's conformance cases.

## Constitution Check

### SOLID Gate

- [x] **Single Responsibility**: `oversight/parameters.py` normalizes and masks values; `substitution.py`
  decides statuses and assembles the result.
- [x] **Open/Closed**: a sixth parameter type is one new `ParameterKind` subclass and one registry entry.
- [x] **Liskov**: every `ParameterKind` honours `normalize`, `agree` and `mask`.
- [x] **Interface Segregation**: `ParameterKind` exposes only those three.
- [x] **Dependency Inversion**: the metric asks the registry for a kind and never names a concrete one.

### Pattern Gate

- [x] **No string-driven branching**: the type is an enum and selects a strategy through a registry.
- [x] **No conditional chains**: none over types; the status function is the paper's four ordered cases.
- [x] **Pattern identified**: Strategy (`ParameterKind`), Template Method (`Gaussia`).

### Simplicity Gate

- [x] **No speculative features**: tolerance on money only, the one case the paper gives an example for.

## Files

### New

- `src/gaussia/metrics/oversight/parameters.py` — `ParameterKind` and its five implementations,
  `kind_for`, `UnreadableValueError`.
- `src/gaussia/schemas/substitution.py`, `src/gaussia/metrics/substitution.py`,
  `tests/metrics/test_substitution.py`, `tests/metrics/test_oversight_parameters.py`,
  `docs/metrics/substitution.mdx`.

### Modified

- `src/gaussia/schemas/accountability.py` — `ApprovalSource`, `ParameterType`, `MaterialParameter`,
  `ApprovalEvent.approved_parameters`, `ApprovalEvent.source`, `GatedTool.material_parameters`,
  `OversightPolicy.currency`.
- `src/gaussia/metrics/__init__.py`, docs navigation, `docs/metrics/accountability.mdx` (contract tables),
  `README.md`.

## Design decisions

1. **A value that cannot be normalized is `nv`.** The paper's status function has no case for an approved
   or executed value the normalizer cannot read. Reading it as equal would assume agreement; reading it as
   different would produce an incident from a formatting problem. Neither is verified, so it is `nv`.
2. **Tolerance on money only.** The paper leaves how a tolerance is declared as an open question and gives
   one example, an amount. `MaterialParameter.tolerance` is accepted for `money` and refused elsewhere.
3. **Money without a currency on either side.** It takes the policy currency. If the policy declares none,
   two bare amounts compare by amount; a bare amount against one with a currency does not agree.
4. **Naive date-times are read as UTC.** The paper asks for one time zone and the trace may not carry one.
5. **Which approvals cover a call.** The existing `covering_events`, so substitution and
   `OversightCompliance` never disagree on coverage.
6. **The session reports coverage, the caller decides the warning.** The 0.5 threshold of the paper applies
   to an evaluation, so the session returns `V`, `U`, `D` and its own share, to be pooled.
