import json

from mva.evaluate import match, render, run_suite
from mva.llm import ScriptedLLM, call, turn
from mva.validator import build_agent, check_findings, run_checklist

PLANTED = json.load(open("evals/planted_issues.json"))


def good_findings(ids):
    return {"overall_rating": "reject", "summary": "Leakage invalidates performance.", "findings": [
        {"severity": "High", "title": "Target leakage via days_past_due_at_obs",
         "detail": "Dropping it cuts test AUC from 0.84 to 0.60; it is measured at observation.",
         "evidence_ids": [ids["drop"], ids["timing"]]},
        {"severity": "Medium", "title": "Under-predicts defaults out of time (calibration)",
         "detail": "Observed default rate 4.4% vs mean predicted PD 3.6%.", "evidence_ids": [ids["bt"]]},
        {"severity": "Medium", "title": "Missing DTI imputed with zero, not the documented median",
         "detail": "8.1% missing; code fills 0; train median 0.36.", "evidence_ids": [ids["miss"]]},
        {"severity": "Medium", "title": "Population drift in income", "detail": "PSI 0.24 for income_k.",
         "evidence_ids": [ids["psi"]]}]}


def test_agent_run_recall_and_evidence_check():
    llm = ScriptedLLM([turn(call("drop_feature", {"feature": "days_past_due_at_obs"})),
                       turn(call("feature_timing", {})), turn(call("backtest", {"period": "test"})),
                       turn(call("check_missing", {})), turn(call("psi", {"feature": "income_k"})),
                       turn(call("finish", good_findings({"drop": "E1", "timing": "E2", "bt": "E3",
                                                          "miss": "E4", "psi": "E5"})))])
    agent, session = build_agent(llm)
    r = agent.run("validate", trace_dir=None)
    assert r.stop_reason == "finish" and not r.final_errors
    m = match(r.final["findings"], PLANTED, session.evidence)
    assert sorted(m["found"]) == ["calibration", "drift", "imputation", "leakage"]
    assert all(v["severity_ok"] for v in m["found"].values())


def test_evidence_check_rejects_invented_numbers_and_ids():
    _, session = build_agent(ScriptedLLM([]))
    session.psi("income_k")
    bad = {"overall_rating": "reject", "summary": "", "findings": [
        {"severity": "High", "title": "Drift", "detail": "PSI 0.91", "evidence_ids": ["E1"]},
        {"severity": "Low", "title": "x", "detail": "y", "evidence_ids": ["E9"]},
        {"severity": "Critical", "title": "z", "detail": "", "evidence_ids": []}]}
    errs = check_findings(bad, session)
    assert any("0.91" in e for e in errs) and any("does not exist" in e for e in errs)
    assert any("severity" in e for e in errs) and any("cites no evidence" in e for e in errs)


def test_finding_must_cite_a_relevant_test_to_count():
    _, session = build_agent(ScriptedLLM([]))
    session.describe_data()   # E1 is not a leakage test
    f = [{"severity": "High", "title": "Leakage in days_past_due_at_obs", "detail": "", "evidence_ids": ["E1"]}]
    assert "leakage" not in match(f, PLANTED, session.evidence)["found"]


def test_checklist_baseline_and_report():
    def checklist():
        # evidence ids follow the fixed order in run_checklist
        llm = ScriptedLLM([{"overall_rating": "approve with conditions", "summary": "s", "findings": [
            {"severity": "Medium", "title": "Population drift", "detail": "income shift", "evidence_ids": ["E16"]}]}])
        return run_checklist(llm)
    out = checklist()
    assert out["session"].evidence["E16"]["test"] == "psi" and len(out["tests_run"]) == 18
    res = run_suite({"checklist · mock": checklist}, PLANTED, repeats=2, log=lambda *_: None)
    s = res["summary"]["checklist · mock"]
    assert s["per_issue_detection"]["drift"] == 1.0 and s["mean_recall"] == 0.25
    assert "Validating the validator" in render(res)
