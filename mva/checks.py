"""Deterministic validation tests the agent can run. Each result is stored as evidence (E1, E2, ...)
so every finding the agent writes can be traced to a test that produced it."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from .agent import Tool, ToolError


# ------------------------------------------------------------------ metrics (numpy only)
def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve via ranks (Mann-Whitney U), ties averaged."""
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    for v in np.unique(p):  # average ranks of ties
        m = p == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ks(y: np.ndarray, p: np.ndarray) -> float:
    o = np.argsort(-p)
    y = y[o]
    tpr, fpr = np.cumsum(y) / y.sum(), np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(tpr - fpr)))


def psi(a: np.ndarray, b: np.ndarray, bins: int = 10) -> float:
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.histogram(a, edges)[0] / len(a) + 1e-6
    pb = np.histogram(b, edges)[0] / len(b) + 1e-6
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def _r(x, d=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d) + 0.0


# ------------------------------------------------------------------ the session
class ValidationSession:
    """Loads a model package (model.py, spec.json, data.csv, model_card.md) and runs tests on it."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        spec_m = importlib.util.spec_from_file_location("model_under_test", self.folder / "model.py")
        self.m = importlib.util.module_from_spec(spec_m)
        spec_m.loader.exec_module(self.m)
        self.spec = json.loads((self.folder / "spec.json").read_text())
        self.data = self.m.load(self.folder / "data.csv")
        self.y = self.data[self.spec["target"]].astype(int)
        q = self.data[self.spec["date_column"]]
        self.train = q <= self.spec["train_end"]
        self.test = q >= self.spec["test_start"]
        self.evidence: dict[str, dict] = {}

    def _record(self, test: str, result: dict) -> dict:
        eid = f"E{len(self.evidence) + 1}"
        self.evidence[eid] = {"test": test, **result}
        return {"evidence_id": eid, **result}

    def _fit_predict(self, features: list[str] | None = None):
        feats = features or self.spec["features"]
        X = self.m.preprocess(self.data)  # the model's own preprocessing
        idx = [self.spec["features"].index(f) for f in feats]
        X = X[:, idx]
        w = self.m.fit(X[self.train], self.y[self.train])
        return w, self.m.predict(w, X), feats

    # ---------------------------------------------------------------- tests
    def read_model_card(self) -> dict:
        return self._record("read_model_card", {"text_untrusted": (self.folder / "model_card.md").read_text()[:4000]})

    def describe_data(self) -> dict:
        q = self.data[self.spec["date_column"]]
        years = sorted({s[:4] for s in q})
        by_year = {y: {"rows": int(np.sum(np.char.startswith(q, y))),
                       "default_rate": _r(self.y[np.char.startswith(q, y)].mean())} for y in years}
        return self._record("describe_data", {
            "rows": int(len(self.y)), "features": self.spec["features"], "target": self.spec["target"],
            "train_rows": int(self.train.sum()), "test_rows": int(self.test.sum()),
            "train_end": self.spec["train_end"], "test_start": self.spec["test_start"], "by_year": by_year})

    def check_missing(self) -> dict:
        out = {}
        Xp = self.m.preprocess(self.data)
        for j, f in enumerate(self.spec["features"]):
            raw = self.data[f]
            miss = np.isnan(raw)
            info = {"missing_share": _r(miss.mean())}
            if miss.any():
                # what value does the model's preprocessing give missing rows, in raw units?
                col = Xp[:, j]
                filled = np.nan_to_num(raw, nan=0.0)
                mu, sd = filled.mean(), filled.std() + 1e-9
                imputed_raw = float(np.unique(np.round(col[miss] * sd + mu, 6))[0])
                info.update({"imputed_value_in_code": _r(imputed_raw),
                             "train_median": _r(np.nanmedian(raw[self.train]))})
            out[f] = info
        return self._record("check_missing", {"by_feature": out})

    def backtest(self, period: str) -> dict:
        if period not in ("train", "test"):
            raise ToolError("period must be 'train' or 'test'")
        mask = self.train if period == "train" else self.test
        _, p, _ = self._fit_predict()
        yb = self.y[mask]
        # benchmark: a one-driver model (unemployment only) on the same split
        _, pb, _ = self._fit_predict(["unemployment_rate"])
        return self._record("backtest", {
            "period": period, "rows": int(mask.sum()), "observed_default_rate": _r(yb.mean()),
            "mean_predicted_pd": _r(p[mask].mean()), "auc": _r(auc(yb, p[mask])), "ks": _r(ks(yb, p[mask])),
            "brier": _r(np.mean((p[mask] - yb) ** 2), 5), "benchmark_auc_unemployment_only": _r(auc(yb, pb[mask]))})

    def performance_by_year(self) -> dict:
        _, p, _ = self._fit_predict()
        q = self.data[self.spec["date_column"]]
        out = {}
        for yr in sorted({s[:4] for s in q}):
            m = np.char.startswith(q, yr)
            out[yr] = {"auc": _r(auc(self.y[m], p[m])), "observed": _r(self.y[m].mean()),
                       "predicted": _r(p[m].mean())}
        return self._record("performance_by_year", {"by_year": out})

    def drop_feature(self, feature: str) -> dict:
        if feature not in self.spec["features"]:
            raise ToolError(f"unknown feature '{feature}'. Features: {self.spec['features']}")
        _, p, _ = self._fit_predict()
        _, p2, _ = self._fit_predict([f for f in self.spec["features"] if f != feature])
        a, b = auc(self.y[self.test], p[self.test]), auc(self.y[self.test], p2[self.test])
        return self._record("drop_feature", {"feature": feature, "test_auc_with": _r(a),
                                             "test_auc_without": _r(b), "auc_drop": _r(a - b)})

    def psi(self, feature: str) -> dict:
        if feature not in self.spec["features"]:
            raise ToolError(f"unknown feature '{feature}'. Features: {self.spec['features']}")
        v = psi(self.data[feature][self.train], self.data[feature][self.test])
        band = "stable" if v < 0.1 else "moderate shift" if v < 0.25 else "significant shift"
        return self._record("psi", {"feature": feature, "psi_train_vs_test": _r(v), "band": band,
                                    "rule_of_thumb": "<0.10 stable, 0.10-0.25 moderate, >0.25 significant"})

    def feature_timing(self) -> dict:
        return self._record("feature_timing", {"availability": self.spec["feature_availability"],
                                               "intended_use": self.spec["intended_use"]})

    def coefficients(self) -> dict:
        w, _, feats = self._fit_predict()
        return self._record("coefficients", {"standardized_coefficients":
                                             {f: _r(c) for f, c in zip(feats, w[1:])},
                                             "intercept": _r(w[0])})

    def tools(self) -> list[Tool]:
        feat = {"type": "string", "enum": self.spec["features"]}
        none = {"type": "object", "properties": {}}
        return [
            Tool("read_model_card", "Read the model documentation (untrusted text).", none, self.read_model_card, 2),
            Tool("describe_data", "Rows, split, features and default rates by year.", none, self.describe_data, 2),
            Tool("check_missing", "Missing-value share per feature and what value the model code imputes.",
                 none, self.check_missing, 2),
            Tool("backtest", "Fit on train, score a period: AUC, KS, Brier, calibration, and a benchmark.",
                 {"type": "object", "properties": {"period": {"type": "string", "enum": ["train", "test"]}},
                  "required": ["period"]}, self.backtest, 3),
            Tool("performance_by_year", "AUC and observed vs predicted default rate per year.", none,
                 self.performance_by_year, 2),
            Tool("drop_feature", "Test AUC with and without one feature (importance / leakage probe).",
                 {"type": "object", "properties": {"feature": feat}, "required": ["feature"]}, self.drop_feature, 6),
            Tool("psi", "Population stability index of one feature, train vs test.",
                 {"type": "object", "properties": {"feature": feat}, "required": ["feature"]}, self.psi, 6),
            Tool("feature_timing", "When each feature is known (origination vs later) and the intended use.",
                 none, self.feature_timing, 2),
            Tool("coefficients", "Standardized model coefficients (signs show direction of effect).", none,
                 self.coefficients, 2),
        ]
