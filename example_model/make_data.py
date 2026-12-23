"""Generate the synthetic loan dataset for the example PD model (seeded, reproducible).

Four issues are planted on purpose, so the validator's own recall can be measured
(see evals/planted_issues.json). Run: python example_model/make_data.py
"""
import csv
from pathlib import Path

import numpy as np

rng = np.random.default_rng(20261223)
QUARTERS = [f"{y}Q{q}" for y in range(2019, 2025) for q in range(1, 5)]
UNEMP = [5.8, 5.7, 5.6, 5.7, 7.8, 13.0, 10.1, 8.9, 8.4, 7.8, 7.2, 6.3, 5.7, 5.1, 5.1, 5.1,
         5.0, 5.3, 5.5, 5.8, 6.1, 6.4, 6.6, 6.7]

rows = []
for qi, q in enumerate(QUARTERS):
    test = q >= "2023Q1"
    n = 250
    ltv = np.clip(rng.beta(7, 3, n), 0.2, 0.98)
    dti = np.clip(rng.normal(0.36, 0.09, n), 0.05, 0.8)
    # PLANTED (drift): income falls and LTV rises in the test period
    income = rng.lognormal(np.log(78 if not test else 66), 0.35, n)
    if test:
        ltv = np.clip(ltv + 0.06, 0.2, 0.99)
    z = -3.5 + 0.22 * (UNEMP[qi] - 6) + 3.0 * (ltv - 0.7) + 3.0 * (dti - 0.36) - 0.012 * (income - 75)
    default = rng.random(n) < 1 / (1 + np.exp(-z))
    # PLANTED (leakage): days past due measured at the OBSERVATION date, after the outcome window opens
    dpd = np.where(default, rng.choice([0, 30, 60, 90], n, p=[0.25, 0.25, 0.25, 0.25]),
                   rng.choice([0, 30], n, p=[0.93, 0.07]))
    # PLANTED (imputation): 8% of DTI missing; the model code fills it with 0, the doc says median
    dti_out = np.where(rng.random(n) < 0.08, np.nan, dti)
    for i in range(n):
        rows.append({"loan_id": f"L{qi:02d}{i:03d}", "quarter": q, "unemployment_rate": UNEMP[qi],
                     "ltv": round(float(ltv[i]), 4),
                     "dti": "" if np.isnan(dti_out[i]) else round(float(dti_out[i]), 4),
                     "income_k": round(float(income[i]), 2), "days_past_due_at_obs": int(dpd[i]),
                     "default_12m": int(default[i])})

out = Path(__file__).with_name("data.csv")
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows to {out}, default rate {np.mean([r['default_12m'] for r in rows]):.3f}")
