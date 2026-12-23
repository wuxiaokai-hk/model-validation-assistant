"""Command line.

    python -m mva review                       # the agent validates example_model/, writes review.md
    python -m mva review --model-dir path/to/your_model
    python -m mva eval --repeats 3             # agent vs checklist on the planted issues
"""
import argparse
import json
import os
import sys
from pathlib import Path

from .evaluate import render, run_suite, save
from .llm import DEFAULT_MODEL, GroqLLM, load_dotenv
from .validator import build_agent, run_checklist


def review_md(final: dict, session, errors: list[str]) -> str:
    L = [f"# Validation review: {session.spec.get('name', '')}", "",
         f"**Overall rating: {final.get('overall_rating', '-')}**", "", final.get("summary", ""), "",
         "## Findings", ""]
    for f in sorted(final.get("findings", []), key=lambda f: {"High": 0, "Medium": 1, "Low": 2}.get(f.get("severity"), 3)):
        L += [f"### {f.get('severity')}: {f.get('title')}", "", f.get("detail", ""), "",
              "Evidence: " + ", ".join(f"`{e}` ({session.evidence.get(e, {}).get('test', '?')})"
                                       for e in f.get("evidence_ids", [])), ""]
    if errors:
        L += ["## ⚠️ Evidence check failed", ""] + [f"- {e}" for e in errors] + [""]
    L += ["## Evidence log", ""]
    for eid, ev in session.evidence.items():
        L.append(f"- `{eid}` {ev['test']}: `{json.dumps({k: v for k, v in ev.items() if k not in ('test', 'text_untrusted')})[:300]}`")
    return "\n".join(L) + "\n"


def main() -> int:
    load_dotenv()
    p = argparse.ArgumentParser(prog="python -m mva")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("review"); r.add_argument("--model-dir", default="example_model")
    r.add_argument("--model", default=os.getenv("GROQ_MODEL", DEFAULT_MODEL))
    e = sub.add_parser("eval"); e.add_argument("--repeats", type=int, default=3)
    e.add_argument("--models", nargs="+", default=[os.getenv("GROQ_MODEL", DEFAULT_MODEL)])
    e.add_argument("--systems", nargs="+", default=["agent", "checklist"], choices=["agent", "checklist"])
    a = p.parse_args()

    if a.cmd == "review":
        agent, session = build_agent(GroqLLM(a.model), a.model_dir)
        res = agent.run("Validate this PD model and report material findings with evidence.")
        for s in res.steps:
            print(f"  [{'ok ' if s.ok else 'ERR'}] {s.tool}({s.arguments[:80]})")
        Path("review.md").write_text(review_md(res.final, session, res.final_errors))
        print(f"\nstop={res.stop_reason} findings={len(res.final.get('findings', []))} "
              f"tokens={res.tokens}\nreview: review.md   trace: runs/{res.run_id}.json")
        return 0

    planted = json.loads(Path("evals/planted_issues.json").read_text())
    systems = {}
    for m in a.models:
        llm = GroqLLM(m)
        if "agent" in a.systems:
            def run_agent(llm=llm):
                agent, session = build_agent(llm)
                r = agent.run("Validate this PD model and report material findings with evidence.")
                return {"final": r.final, "final_errors": r.final_errors, "session": session,
                        "stop_reason": r.stop_reason, "llm_calls": r.llm_calls, "tokens": r.tokens,
                        "seconds": r.seconds, "tests_run": [s.tool for s in r.steps]}
            systems[f"agent · {m}"] = run_agent
        if "checklist" in a.systems:
            systems[f"checklist · {m}"] = lambda llm=llm: run_checklist(llm)
    results = run_suite(systems, planted, repeats=a.repeats)
    path = save(results)
    Path("validator_eval.md").write_text(render(results))
    print(f"\nresults: {path}\nreport:  validator_eval.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
