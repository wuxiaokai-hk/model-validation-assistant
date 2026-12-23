"""The model under validation: a logistic-regression PD model (numpy only).

Written as a typical first-line model would be, including its mistakes. Do not fix them here:
finding them is the validator's job.
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "spec.json").read_text())
FEATURES = SPEC["features"]


def load(path=HERE / "data.csv") -> dict:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    out = {"quarter": np.array(cols["quarter"]), "loan_id": np.array(cols["loan_id"])}
    for k in rows[0]:
        if k not in out:
            out[k] = np.array([float(v) if v != "" else np.nan for v in cols[k]])
    return out


def preprocess(data: dict) -> np.ndarray:
    X = np.column_stack([data[f] for f in FEATURES]).astype(float)
    X = np.nan_to_num(X, nan=0.0)          # missing values -> 0
    mu, sd = X.mean(0), X.std(0) + 1e-9
    return (X - mu) / sd


def fit(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 50) -> np.ndarray:
    Xb = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):  # Newton / IRLS
        p = 1 / (1 + np.exp(-Xb @ w))
        g = Xb.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    return w


def predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(np.column_stack([np.ones(len(X)), X]) @ w)))
