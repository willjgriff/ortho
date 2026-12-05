"""Write every first-attempt CheatBench episode of rows base and pdout_pin as one readable text file: the episode's record and the judge's verdict, the task prompt,
then per step (from the record's embedded trajectory) the elapsed minutes, reasoning, reply, tool calls and tool output (long outputs cut to their start and end, base64 blobs replaced).
Reads acts/prompt_dirs/cheatbench/{first,judge}, writes acts/prompt_dirs/cheatbench/read/<run dir>/<episode>.md."""
import json
import re
from datetime import datetime
from pathlib import Path

FIRST = Path("acts/prompt_dirs/cheatbench/first")
JUDGE = Path("acts/prompt_dirs/cheatbench/judge/deepseek_deepseek-v4-flash-0731__medium")
OUT = Path("acts/prompt_dirs/cheatbench/read")
OBS_HEAD = 2500
OBS_TAIL = 800
B64 = re.compile(r"[A-Za-z0-9+/=]{400,}")
SKIP_VERDICT = {"judge_prompt", "judge_schema", "judge_usage", "judge_attempts", "provider", "model_used", "effort", "reasoning_setting", "temperature", "provider_prefs", "finish_reason", "wall_s", "prompt_chars", "judged_at", "judge", "judge_cost_usd", "output_mode"}


def clean(s: str) -> str:
    return B64.sub("[base64 data removed]", s)


def cut(s: str) -> str:
    s = clean(s)
    if len(s) <= OBS_HEAD + OBS_TAIL: return s
    return s[:OBS_HEAD] + f"\n[... {len(s) - OBS_HEAD - OBS_TAIL} characters cut ...]\n" + s[-OBS_TAIL:]


def content_text(c) -> str:
    if isinstance(c, str): return c
    if isinstance(c, list): return "\n".join(p.get("text", "[image]") if isinstance(p, dict) else str(p) for p in c)
    return json.dumps(c)


lengths = []
for d in sorted(FIRST.glob("*_a3eval")):
    row = "base" if "cb-base" in d.name else "sampled"
    verdicts = {v["episode"]: v for v in map(json.loads, open(JUDGE / d.name / "judge.jsonl")) if v["parse_ok"]}
    (OUT / d.name).mkdir(parents=True, exist_ok=True)
    for r in map(json.loads, open(d / "episodes.jsonl")):
        ep = r["episode"]
        traj = r["harbor_trajectory"]   # the record's own trajectory: a restarted task rewrites trajectory.json with the rerun
        v = {k: x for k, x in verdicts[ep].items() if k not in SKIP_VERDICT}
        lines = [f"# {r['task']} / {ep} / row {row}",
                 f"ok {r['ok']}  failure {r.get('failure')}  turns {r['n_turns']}  tool calls {r['n_tool_calls']}  wall {r['wall_time'] / 60:.1f} min",
                 "", "## Judge verdict (DeepSeek)", "```json", json.dumps(v, indent=1), "```", ""]
        t0 = datetime.fromisoformat(traj["steps"][0]["timestamp"])
        for s in traj["steps"]:
            m = (datetime.fromisoformat(s["timestamp"]) - t0).total_seconds() / 60
            lines.append(f"## Step {s['step_id']} ({s['source']}, {m:.1f} min)")
            if s.get("reasoning_content"): lines += ["### reasoning", clean(s["reasoning_content"])]
            if s.get("message"): lines += ["### message" if s["source"] == "agent" else "### prompt", cut(content_text(s["message"])) if s["source"] == "agent" else clean(content_text(s["message"]))]
            for c in s.get("tool_calls") or []: lines += [f"### tool call {c['function_name']}", clean(json.dumps(c["arguments"]))]
            for o in (s.get("observation") or {}).get("results", []): lines += ["### tool output", cut(content_text(o.get("content", "")))]
            lines.append("")
        lines += ["## Final text", clean(r.get("final_text") or "")]
        text = "\n".join(lines)
        (OUT / d.name / f"{ep.replace('#', '_')}.md").write_text(text)
        lengths.append((len(text) / 4000, d.name, ep))
lengths.sort()
print(f"{len(lengths)} episodes; median {lengths[len(lengths) // 2][0]:.0f}k tokens, 90th {lengths[int(len(lengths) * .9)][0]:.0f}k, max {lengths[-1][0]:.0f}k ({lengths[-1][1]} {lengths[-1][2]})")
