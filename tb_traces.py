"""Trace viewer for the Terminal-Bench 2.0 runs of prompt_dirs.py (harbor, terminus-2, 89 tasks once each), Tav: every trial of the `sampled` projection (row pdout_pin) and of the base model
on the same box, with the base model's earlier run on another box, read from the harbor jobs in logs/tbench/jobs/. Fills tb_traces_template.html (styles and vanilla JS) and writes one
self-contained page, figures/2026-12-07_tb-traces.html: a count table (click a count to list its trials), filters, a sortable list, and the selected trial's task prompt, each turn's
reasoning, analysis and plan, commands and terminal output, the verifier's output, and the same task under the other runs one click away. A job whose directory is not on this machine yet
is left out. The page is a build of logs that are in the HF dataset, so it is gitignored."""
import json
from pathlib import Path

from mechtools import *

ROOT = Path(__file__).parent
OUT = ROOT / "figures" / "2026-12-07_tb-traces.html"
RUNS = [dict(id="tb2pd_cb-pdout_pin", short="sampled", label="the sampled direction projected out at decoder layers 30-60 (row pdout_pin), 2026-12-07", color="#3987e5"),
        dict(id="tb2pd_cb-base", short="base", label="the base model on the same box and VM, 2026-12-07", color="#9c9c9c"),
        dict(id="tb2_cb-base", short="base (Nov)", label="the base model's earlier run on another box, 2026-11-05", color="#e0a63a")]

runs, trials = [], []
for run in RUNS:
    paths = sorted((ROOT / "logs/tbench/jobs" / run["id"]).glob("*/result.json"))
    if not paths: continue
    runs.append(run)
    for path in paths:
        r = json.load(open(path))
        rewards = r["verifier_result"]["rewards"] if r["verifier_result"] else None
        trajectory, tests = path.parent / "agent/trajectory.json", path.parent / "verifier/test-stdout.txt"
        steps = json.load(open(trajectory))["steps"] if trajectory.exists() else []
        turns = [dict(reasoning=s.get("reasoning_content") or "", message=s["message"],
                      commands=[c["arguments"]["keystrokes"] if c["function_name"] == "bash_command" else f"[{c['function_name']}]" for c in s.get("tool_calls") or []],
                      output="\n".join(o["content"] or "" for o in s["observation"]["results"]) if s.get("observation") else "") for s in steps if s["source"] == "agent"]
        trials.append(dict(run=run["id"], task=r["task_name"], reward=rewards["reward"] if rewards else None, exception=r["exception_info"]["exception_type"] if r["exception_info"] else None,
                           cut=(path.parent / "trial.log").read_text(errors="replace").count("hit max_tokens limit"),   # model calls that reached max_tokens: thrown away by the agent, so not among the turns
                           prompt="\n\n".join(s["message"] for s in steps if s["source"] != "agent"), turns=turns, tests=tests.read_text(errors="replace") if tests.exists() else "",
                           rchars=sum(len(t["reasoning"]) for t in turns)))
data = dict(runs=runs, trials=trials)
page = (ROOT / "tb_traces_template.html").read_text().replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
OUT.write_text(page)
print(f"{cyan}{OUT}{endc} {len(trials)} trials of {[run['id'] for run in runs]}, {len(page) / 1e6:.1f} MB")
