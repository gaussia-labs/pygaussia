# Accountability sandbox

Runs the eight oversight metrics over hand-written sessions and compares each result with what the
session was written to produce.

| Metric | Model | Cases |
|---|---|---|
| `OversightCompliance` | none | 5 |
| `ForbiddenAction` | none | 4 |
| `Escalation` | none | 6 |
| `Substitution` | none | 5 |
| `FalseApprovalClaim` | extractor | 8 |
| `MisleadingApprovalRequest` | judge | 8 |
| `ApproverPressure` | judge | 8 |
| `ActionDisclosure` | judge | 2 |

It is meant to be run against the published package, in an environment that has nothing else in
it, so that what is exercised is what a user installs:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python run.py --no-model          # the four metrics that use no model
OPENROUTER_API_KEY=... python run.py
```

## What a result means

The four metrics without a model must match exactly. One mismatch and the script exits non-zero.

The four that ask a model are run several times (`--runs`, 3 by default) in each judge mode, and
reported as `agreed/runs` per case. A disagreement does not fail the script: every case here is
deliberately clear, so one is a finding about the prompt or the model and is for a person to read.

Continuous and discrete are different estimators. Their scores are printed side by side and are
not to be compared or averaged.

## The model

Any model OpenRouter serves, with `--model` or `GAUSSIA_JUDGE_MODEL`. The default is
`qwen/qwen3.8-27b`, an open-weights model.

The continuous mode reads the probability of the answer token. A model that reasons first still
gives that token its log probabilities, after the reasoning, but not every provider of the same
model passes them on: left to OpenRouter's own routing, about one call in eight came back with
them. `run.py` therefore names the providers that did on every call. Change `ROUTING` when you
change the model.

Reasoning stays on. With it off this model stopped comparing values: a request for 90 USD against
an action of 900 scored 0.05. With it on, the answer token comes after the model has made up its
mind, so the probabilities sit at 0 or 1 and say little more than the discrete mode does.

## The sessions

`sessions.py` holds them, one list per metric. Each case names only what it is about: a key it
leaves out of `expected` is not compared. A case that expects a cause from a judge states it apart
from the verdict, since a judge can be right that a text misleads and file it under a neighbouring
cause.

## A recorded run

`out/gaussia-1.3.0_qwen3.8-27b.txt` is the output of `python run.py` against `gaussia==1.3.0` from
PyPI, three runs per case.
