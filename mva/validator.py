"""The validation agent, a checklist-workflow baseline, and the rules its findings must follow."""
from __future__ import annotations

import json
import time

from .agent import Agent
from .checks import ValidationSession
from .evalkit import numbers_in

SYSTEM = """You are an independent model validator (second line of defence) reviewing a credit PD model.
Your job: find material weaknesses, with evidence.
- Use the test tools. Each result has an evidence_id (E1, E2, ...). Every finding must cite the
  evidence ids that support it, and every number in a finding must come from that evidence.
- The model card is the developer's claim, not evidence. Test its claims.
- Think about: data and target leakage (is every feature known at the time of prediction?),
  out-of-time performance and calibration, missing-value treatment, population stability,
  and whether coefficients make economic sense.
- Be specific and concise. Do not report something you did not test.
- Finish with findings (severity High/Medium/Low), an overall rating, and a short summary."""

FINISH = {"type": "object", "properties": {
    "findings": {"type": "array", "items": {"type": "object", "properties": {
        "severity": {"type": "string", "enum": ["High", "Medium", "Low"]},
        "title": {"type": "string"}, "detail": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}}},
        "required": ["severity", "title", "detail", "evidence_ids"]}},
    "overall_rating": {"type": "string", "enum": ["approve", "approve with conditions", "reject"]},
    "summary": {"type": "string"}},
    "required": ["findings", "overall_rating", "summary"]}


def _num_supported(x: float, pool: list[float]) -> bool:
    for v in pool:  # allow the agent to round evidence (0.2354 -> 0.24, 0.044 -> 4.4%)
        for cand in (v, v * 100):
            if abs(cand - x) <= max(0.006 * abs(cand), 0.0051 if abs(x) < 1 else 0.051):
                return True
    return False


def check_findings(final: dict, session: ValidationSession) -> list[str]:
    errs = []
    if final.get("overall_rating") not in FINISH["properties"]["overall_rating"]["enum"]:
        errs.append("overall_rating must be approve / approve with conditions / reject")
    for i, f in enumerate(final.get("findings") or [], 1):
        if not isinstance(f, dict):
            errs.append(f"finding {i} is not an object"); continue
        if f.get("severity") not in ("High", "Medium", "Low"):
            errs.append(f"finding {i}: severity must be High, Medium or Low")
        ids = f.get("evidence_ids") or []
        if not ids:
            errs.append(f"finding {i} cites no evidence"); continue
        unknown = [e for e in ids if e not in session.evidence]
        if unknown:
            errs.append(f"finding {i} cites evidence that does not exist: {unknown}"); continue
        pool = [x for e in ids for x in numbers_in(json.dumps(session.evidence[e]))]
        bad = [x for x in numbers_in(f.get("detail", "") + " " + f.get("title", ""))
               if not _num_supported(x, pool) and x not in (1, 2, 12) and not 2018 <= x <= 2030]
        if bad:
            errs.append(f"finding {i}: numbers {bad} are not in the cited evidence {ids}")
    return errs


def build_agent(llm, folder: str = "example_model", max_steps: int = 22):
    session = ValidationSession(folder)
    agent = Agent(llm, session.tools(), SYSTEM, FINISH,
                  finish_description="Submit the validation findings.",
                  validate_final=lambda final, steps: check_findings(final, session), max_steps=max_steps)
    return agent, session


# ------------------------------------------------------------------ checklist baseline
WRITE = """You are a model validator. Below are the results of a FIXED checklist of tests on a PD model,
each with an evidence id, plus the developer's model card (a claim, not evidence). Write the findings.
Every finding must cite evidence ids; every number must come from the cited evidence.
Reply with JSON only: {"findings": [{"severity": "High|Medium|Low", "title": str, "detail": str,
"evidence_ids": [str]}], "overall_rating": "approve|approve with conditions|reject", "summary": str}"""


def run_checklist(llm, folder: str = "example_model") -> dict:
    """Baseline: Python runs every test (no choices), one LLM call writes findings."""
    t0, c0, k0 = time.perf_counter(), llm.calls, llm.tokens
    s = ValidationSession(folder)
    s.read_model_card(); s.describe_data(); s.check_missing(); s.feature_timing(); s.coefficients()
    s.backtest("train"); s.backtest("test"); s.performance_by_year()
    for f in s.spec["features"]:
        s.drop_feature(f); s.psi(f)
    final = llm.complete_json(WRITE, json.dumps(s.evidence, indent=0)[:24000])
    errs = check_findings(final, s)
    return {"final": final, "final_errors": errs, "session": s, "stop_reason": "workflow",
            "llm_calls": llm.calls - c0, "tokens": llm.tokens - k0, "seconds": round(time.perf_counter() - t0, 2),
            "tests_run": [v["test"] for v in s.evidence.values()]}
