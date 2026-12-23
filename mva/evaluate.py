"""Validate the validator: run it repeatedly on a model with KNOWN planted issues and measure
recall per issue, reliability (did it find all of them every time?), evidence validity and cost."""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

from .evalkit import pass_hat_k, wilson

SEV = {"Low": 0, "Medium": 1, "High": 2}


def match(findings: list[dict], planted: list[dict], evidence: dict) -> dict:
    """A planted issue counts as found if one finding mentions it AND cites evidence from a relevant test."""
    found, used = {}, set()
    for p in planted:
        for i, f in enumerate(findings):
            text = (f.get("title", "") + " " + f.get("detail", "")).lower()
            tests = {evidence.get(e, {}).get("test") for e in f.get("evidence_ids", [])}
            if any(k.lower() in text for k in p["keywords"]) and tests & set(p["evidence_tools"]):
                found[p["id"]] = {"finding": i, "severity_ok":
                                  SEV.get(f.get("severity"), -1) >= SEV[p["severity_min"]]}
                used.add(i)
                break
    return {"found": found, "extra_findings": [f.get("title") for i, f in enumerate(findings) if i not in used]}


def run_suite(systems: dict, planted: list[dict], repeats: int = 3, log=print) -> dict:
    """systems: name -> fn() returning {"final", "final_errors", "session", "stop_reason", ...}"""
    rows = []
    for name, fn in systems.items():
        for i in range(repeats):
            try:
                out = fn()
                final = out.get("final") or {}
                m = match(final.get("findings") or [], planted, out["session"].evidence)
            except Exception as e:
                out, final, m = {"stop_reason": f"crash: {e}"[:200]}, {}, {"found": {}, "extra_findings": []}
            row = {"system": name, "repeat": i, "found": sorted(m["found"]),
                   "severity_ok": {k: v["severity_ok"] for k, v in m["found"].items()},
                   "extra_findings": m["extra_findings"], "n_findings": len(final.get("findings") or []),
                   "evidence_valid": not out.get("final_errors"), "rating": final.get("overall_rating"),
                   "stop_reason": out.get("stop_reason"), "llm_calls": out.get("llm_calls", 0),
                   "tokens": out.get("tokens", 0), "seconds": out.get("seconds", 0),
                   "tests_run": out.get("tests_run", [])}
            rows.append(row)
            log(f"  {name:<34} #{i} found {len(row['found'])}/{len(planted)} {row['found']} "
                f"extra={len(row['extra_findings'])} rating={row['rating']}")
    return {"created": datetime.now().isoformat(timespec="seconds"), "repeats": repeats,
            "planted": planted, "rows": rows, "summary": summarize(rows, planted)}


def summarize(rows: list[dict], planted: list[dict]) -> dict:
    out = {}
    groups = defaultdict(list)
    for r in rows:
        groups[r["system"]].append(r)
    for name, rs in groups.items():
        n = len(rs)
        per_issue = {p["id"]: sum(p["id"] in r["found"] for r in rs) for p in planted}
        all_found = sum(len(r["found"]) == len(planted) for r in rs)
        recall = sum(len(r["found"]) for r in rs) / (n * len(planted))
        out[name] = {
            "runs": n, "mean_recall": recall, "per_issue_detection": {k: v / n for k, v in per_issue.items()},
            "all_found_runs": all_found, "all_found_ci95": wilson(all_found, n),
            "pass_hat_k_all_found": pass_hat_k(n, all_found, n),
            "evidence_valid_rate": sum(r["evidence_valid"] for r in rs) / n,
            "severity_ok_rate": (sum(sum(r["severity_ok"].values()) for r in rs) /
                                 max(1, sum(len(r["severity_ok"]) for r in rs))),
            "mean_extra_findings": sum(len(r["extra_findings"]) for r in rs) / n,
            "ratings": {k: sum(r["rating"] == k for r in rs) for k in {r["rating"] for r in rs}},
            "tokens": sum(r["tokens"] for r in rs), "llm_calls": sum(r["llm_calls"] for r in rs),
            "mean_seconds": sum(r["seconds"] for r in rs) / n,
            "stop_reasons": {k: sum(r["stop_reason"] == k for r in rs) for k in {r["stop_reason"] for r in rs}}}
    return out


def render(results: dict) -> str:
    S, P = results["summary"], results["planted"]
    names = list(S)
    L = ["# Validating the validator", "",
         f"_Generated {date.today().isoformat()}. Each system reviewed the same example PD model "
         f"{results['repeats']} times. The model has {len(P)} planted issues._", "",
         "## Planted issues (ground truth)", ""]
    L += [f"- **{p['id']}** (at least {p['severity_min']}): {p['description']}" for p in P]
    L += ["", "## Results", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    rows = [("Mean recall", lambda s: f"{s['mean_recall']:.0%}"),
            ("Runs finding ALL issues (95% CI)", lambda s: f"{s['all_found_runs']}/{s['runs']} "
                                                          f"({s['all_found_ci95'][0]:.0%}–{s['all_found_ci95'][1]:.0%})"),
            ("pass^k (all found, every run)", lambda s: f"{s['pass_hat_k_all_found']:.2f}"),
            ("Findings pass evidence check", lambda s: f"{s['evidence_valid_rate']:.0%}"),
            ("Severity at least as required", lambda s: f"{s['severity_ok_rate']:.0%}"),
            ("Extra findings per run (review by hand)", lambda s: f"{s['mean_extra_findings']:.1f}"),
            ("Ratings given", lambda s: ", ".join(f"{k}: {v}" for k, v in s["ratings"].items())),
            ("Tokens (total)", lambda s: f"{s['tokens']:,}"), ("LLM calls", lambda s: str(s["llm_calls"])),
            ("Mean seconds per run", lambda s: f"{s['mean_seconds']:.1f}")]
    for label, fn in rows:
        L.append(f"| {label} | " + " | ".join(fn(S[n]) for n in names) + " |")
    L += ["", "**Detection rate per planted issue**", "", "| Issue | " + " | ".join(names) + " |",
          "|---|" + "---|" * len(names)]
    for p in P:
        L.append(f"| {p['id']} | " + " | ".join(f"{S[n]['per_issue_detection'][p['id']]:.0%}" for n in names) + " |")
    L += ["", "## How to read this", "",
          "- **Recall** is what matters most for a validator: a missed leakage issue is a model that goes to "
          "production with inflated performance.",
          "- **Extra findings** are not automatically wrong. Read them: some are valid observations beyond the "
          "planted set (the example model also standardizes inputs using the scored sample's own statistics).",
          "- **Evidence check**: every finding had to cite test results that exist, and every number had to "
          "appear in that evidence. Runs that failed it were sent back to the model to fix.",
          "- The **checklist** baseline runs every test in a fixed order and asks the LLM only to write. If it "
          "matches the agent's recall at lower cost, the agent's autonomy isn't paying for itself.", ""]
    return "\n".join(L)


def save(results: dict, folder: str = "eval_results") -> Path:
    d = Path(folder); d.mkdir(parents=True, exist_ok=True)
    p = d / f"results_{datetime.now():%Y%m%d_%H%M%S}.json"
    clean = {**results, "rows": [{k: v for k, v in r.items()} for r in results["rows"]]}
    p.write_text(json.dumps(clean, indent=1, default=str))
    return p
