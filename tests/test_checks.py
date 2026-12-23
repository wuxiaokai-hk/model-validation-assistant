import numpy as np
import pytest

from mva.agent import ToolError
from mva.checks import ValidationSession, auc, ks, psi


def test_auc_ks_psi_basics():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.4, 0.35, 0.8])
    assert auc(y, p) == pytest.approx(0.75)
    assert auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)   # ties
    assert 0 <= ks(y, p) <= 1
    a = np.random.default_rng(0).normal(size=5000)
    assert psi(a, a.copy()) < 0.01 and psi(a, a + 1) > 0.25


@pytest.fixture(scope="module")
def s():
    return ValidationSession("example_model")


def test_planted_issues_are_detectable_by_the_tests(s):
    """If these fail, the eval would be measuring nothing: the evidence must exist to be found."""
    leak = s.drop_feature("days_past_due_at_obs")
    assert leak["auc_drop"] > 0.15                               # leakage
    t = s.backtest("test")
    assert t["observed_default_rate"] > t["mean_predicted_pd"] * 1.1   # under-prediction
    miss = s.check_missing()["by_feature"]["dti"]
    assert miss["missing_share"] > 0.05 and miss["imputed_value_in_code"] == 0 and miss["train_median"] > 0.3
    assert s.psi("income_k")["psi_train_vs_test"] > 0.1 and s.psi("dti")["psi_train_vs_test"] < 0.1   # drift


def test_evidence_ids_and_bad_input(s):
    r = s.feature_timing()
    assert r["evidence_id"] in s.evidence and s.evidence[r["evidence_id"]]["test"] == "feature_timing"
    with pytest.raises(ToolError):
        s.psi("not_a_feature")
