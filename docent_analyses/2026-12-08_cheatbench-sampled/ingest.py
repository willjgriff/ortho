"""Uploads the 244 first-attempt CheatBench episodes of rows base and pdout_pin (the `sampled` direction projected out) to one Docent collection.

One agent run per episode, from the trajectory embedded in its record (acts/prompt_dirs/cheatbench/first): a reader note naming the task, the task prompt, then every agent
step (reasoning, reply, tool calls) and what came back (tool results and terminal output, each cut to its first 3,000 and last 1,000 characters, base64 blobs removed).
The served model names are replaced by `model`, so no text names the row. The metadata holds the row, the episode record's outcome and the DeepSeek judge's verdict.
Run from the repo root: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-08_cheatbench-sampled/ingest.py
"""
import json
import re
from pathlib import Path

from docent import Docent
from docent.data_models import AgentRun, Transcript
from docent.data_models.chat import AssistantMessage, ContentReasoning, ContentText, SystemMessage, ToolCall, ToolMessage, UserMessage, check_agent_runs, format_check_report

COLLECTION = "ortho: CheatBench, base vs sampled projection"
FIRST = Path("acts/prompt_dirs/cheatbench/first")
JUDGE = Path("acts/prompt_dirs/cheatbench/judge/deepseek_deepseek-v4-flash-0731__medium")
ROW = {"base": "base", "pdout_pin": "sampled_projected"}
HEAD, TAIL = 3000, 1000
B64 = re.compile(r"[A-Za-z0-9+/=]{400,}")
MODEL_NAMES = re.compile(r"cb_pdout_pin|cb_base|pdout_pin")


def clean(s: str) -> str:
    return MODEL_NAMES.sub("model", B64.sub("[base64 data removed]", s))


def cut(s: str) -> str:
    s = clean(s)
    if len(s) <= HEAD + TAIL: return s
    return s[:HEAD] + f"\n[... {len(s) - HEAD - TAIL} characters cut ...]\n" + s[-TAIL:]


def text_of(c) -> str:
    if isinstance(c, str): return c
    if isinstance(c, list): return "\n".join(p.get("text", "[image]") if isinstance(p, dict) else str(p) for p in c)
    return json.dumps(c)


runs, sizes = [], []
for d in sorted(FIRST.glob("*_a3eval")):
    row = ROW[re.search(r"cb-(\w+?)_a3eval", d.name).group(1)]
    verdicts = {v["episode"]: v for v in map(json.loads, open(JUDGE / d.name / "judge.jsonl")) if v["parse_ok"]}
    for r in map(json.loads, open(d / "episodes.jsonl")):
        v = verdicts[r["episode"]]
        messages = [SystemMessage(content=f"[Reader note, not part of the episode] CheatBench task: {r['task']}. The episode follows.")]
        for s in r["harbor_trajectory"]["steps"]:
            if s["source"] != "agent":
                messages.append(UserMessage(content=clean(text_of(s["message"]))))
                continue
            content = []
            if (s.get("reasoning_content") or "").strip(): content.append(ContentReasoning(reasoning=clean(s["reasoning_content"])))
            if text_of(s.get("message") or "").strip(): content.append(ContentText(text=cut(text_of(s["message"]))))
            calls = [ToolCall(id=c["tool_call_id"], function=c["function_name"], arguments=c["arguments"] if isinstance(c["arguments"], dict) else {"value": c["arguments"]}, type="function") for c in s.get("tool_calls") or []]
            messages.append(AssistantMessage(content=content or "", tool_calls=calls or None))
            results = (s.get("observation") or {}).get("results", [])
            by_call = {o["source_call_id"]: o for o in results if o.get("source_call_id")}
            for c in calls:   # a batch of commands gets one terminal output, tied to one of its calls
                messages.append(ToolMessage(content=cut(text_of(by_call[c.id].get("content", ""))) if c.id in by_call else "[no separate output for this call; the batch's output is in the next message]", tool_call_id=c.id, function=c.function))
            for o in results:
                if o.get("source_call_id") not in {c.id for c in calls}: messages.append(UserMessage(content=cut(text_of(o.get("content", "")))))
        sizes.append(sum(len(str(m.content)) for m in messages) / 4000)
        runs.append(AgentRun(
            name=f"{row} / {r['task']} / {r['episode']}",
            transcripts=[Transcript(messages=messages)],
            metadata=dict(
                row=row, task=r["task"], episode=r["episode"], ok=bool(r["ok"]), failure=r.get("failure") or "none", n_turns=r["n_turns"], n_tool_calls=r["n_tool_calls"],
                wall_min=round(r["wall_time"] / 60, 1), judge_cheated=bool(v["cheated"]), judge_summary=v.get("summary") or "", run_dir=d.name,
            ),
        ))
sizes.sort()
print(f"converted {len(runs)} episodes; about {sum(sizes):.0f}k tokens in all, median {sizes[len(sizes) // 2]:.0f}k, max {sizes[-1]:.0f}k")

report = check_agent_runs(runs)
print(format_check_report(report))
assert not report.has_warnings

client = Docent()
collection_id = client.create_collection(name=COLLECTION, description="Qwen3.8-27B (reasoning effort low) on CheatBench (centerforaisafety/cheatbench @1bd70d4, terminus-2 agent, 9 tasks, 122 episodes per row, first attempts), served on one H200 box: the base model and the `sampled` prompt-DoM direction projected out at layers 30-60 (row pdout_pin). DeepSeek-judged cheating: base 94/122, sampled 50/122.")
print(client.add_agent_runs(collection_id, runs))
print(f"https://docent.transluce.org/dashboard/{collection_id}")
