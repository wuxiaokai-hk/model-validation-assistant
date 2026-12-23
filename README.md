# model-validation-assistant

**An LLM agent that validates a credit PD model, and an evaluation that validates the validator.**

The agent acts like a second-line model validator. It reads the developer's model card, chooses which
tests to run (backtests, leakage probes, PSI, missing-value checks, coefficient signs), and writes
findings with severities and an overall rating. Two rules make it auditable:

1. **Every test result is evidence with an id** (`E1`, `E2`, …).
2. **Every finding must cite evidence, and every number in it must appear in that evidence.**
   Python checks this. Findings that fail go back to the model to fix. No evidence, no finding.

Then the question a model-risk team would ask: *how good is this validator?* The example model
has **four planted issues**, so we can measure recall, per-issue detection, reliability across
repeated runs, and cost, and compare the agent against a fixed-checklist baseline.

## The example model (with planted issues)

`example_model/` is a complete model package: `data.csv` (6,000 synthetic loans, 2019–2024),
`model.py` (logistic regression in numpy), `spec.json`, and `model_card.md` (the developer's claims).

| Planted issue | What the tests show |
|---|---|
| **Target leakage**: `days_past_due_at_obs` is measured after origination | dropping it cuts out-of-time AUC from ~0.84 to ~0.60 |
| **Calibration**: PDs under-predict out of time | test: observed default rate ~4.4% vs mean predicted ~3.6% |
| **Imputation**: missing DTI filled with 0, but the card says median | 8% missing, code imputes 0, training median 0.36 |
| **Drift**: income and LTV shift between development and test; the card claims stability | PSI 0.24 (income), 0.18 (LTV) |

`make_data.py` regenerates the data from a fixed seed. `tests/test_checks.py` asserts that each planted
issue is actually visible to the tests, so the evaluation can't quietly measure nothing.

## Tools the agent can use

`read_model_card` · `describe_data` · `check_missing` · `backtest(train|test)` · `performance_by_year` ·
`drop_feature(f)` · `psi(f)` · `feature_timing` · `coefficients`

All are numpy, deterministic and unit-tested, and each has a call budget. The metrics (AUC by ranks,
KS, Brier, PSI) are implemented from scratch.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                       # 15 offline tests, no key needed

cp .env.example .env                      # free key from console.groq.com/keys
python -m mva review                      # agent reviews example_model/ -> review.md
python -m mva eval --repeats 3            # agent vs checklist on the planted issues -> validator_eval.md
```

To review your own model, give it the same layout (`model.py` with `load/preprocess/fit/predict`,
`spec.json`, `data.csv`, `model_card.md`) and run `python -m mva review --model-dir path/to/model`.

## What the evaluation reports

- **Recall** of planted issues, overall and per issue. A planted issue only counts if a finding
  mentions it *and* cites a relevant test (e.g. leakage needs `drop_feature` or `feature_timing`).
- **Runs that found all four**, with a 95% interval, and **pass^k**: did it find all of them *every* time?
- **Evidence-check pass rate** and whether severities were high enough.
- **Extra findings** for human review. Some are real: the example model also standardizes inputs
  with the scored sample's own statistics.
- **Agent vs. checklist:** the checklist runs every test in a fixed order and uses the LLM only to write.
  If it matches the agent's recall at lower cost, the autonomy isn't paying for itself.

## Layout

| Path | What |
|---|---|
| `mva/agent.py` | the agent loop and its guardrails (generic) |
| `mva/checks.py` | the validation tests, metrics and evidence store |
| `mva/validator.py` | the system prompt, the evidence rules, and the checklist baseline |
| `mva/evaluate.py` | matching findings to planted issues, metrics and the report |
| `example_model/` | the model under review, with planted issues |
