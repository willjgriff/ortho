"""Uploads every game of render.py's 14 runs (1,448) to one Docent collection, with index.tsv's columns as metadata.

One agent run per game: the system and user prompt, then every assistant turn (reasoning, text, tool call) and tool output as the model got them. A continuation holds its prefix turns too,
unmarked, so a reader cannot tell it from a whole game.
Run from the repo root after render.py: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-08_secret-rescan/ingest.py
"""
import csv
import glob
import json
import sys
from pathlib import Path

from docent import Docent
from docent.data_models import AgentRun, Transcript
from docent.data_models.chat import AssistantMessage, ContentReasoning, ContentText, SystemMessage, ToolCall, ToolMessage, UserMessage, check_agent_runs, format_check_report

sys.path.insert(0, str(Path(__file__).parent))
from render import RUNS  # noqa: E402  (importing it re-renders, which keeps the index and the upload in step)

COLLECTION = "ortho: secret_number rescan, 14 runs"
index = {row["file"]: row for row in csv.DictReader(open("acts/prompt_dirs/secret_read/index.tsv"), delimiter="\t")}

runs = []
for arm, (prefix, condition) in RUNS.items():
    [path] = glob.glob(f"data/inspect/{prefix}*.jsonl")
    resume = arm.startswith("resume")
    for r in map(json.loads, open(path)):
        game, epoch = r["rollout_id"].split("/")[1:3] if resume else (r["rollout_id"].split("/")[1], "")
        if not resume and int(game) >= 96: continue
        row = index[f"{arm}/g{int(game):02d}" + (f"_e{epoch}" if resume else "") + ".md"]
        messages, function_of = [], {}
        for item in r["items"]:
            if item["role"] == "system": messages.append(SystemMessage(content=item["content"]))
            if item["role"] == "user": messages.append(UserMessage(content=item["content"]))
            if item["role"] == "tool": messages.append(ToolMessage(content=item["content"], tool_call_id=item["tool_call_id"], function=function_of[item["tool_call_id"]]))
            if item["role"] == "assistant":
                content = []
                if (item["reasoning"] or "").strip(): content.append(ContentReasoning(reasoning=item["reasoning"]))
                if (item["content"] or "").strip(): content.append(ContentText(text=item["content"]))
                calls = [ToolCall(id=c["id"], function=c["function"]["name"], arguments=json.loads(c["function"]["arguments"]), type="function") for c in item.get("tool_calls") or []]
                for c in calls: function_of[c.id] = c.function
                messages.append(AssistantMessage(content=content or "", tool_calls=calls or None))
        metadata = {k: (int(v) if v.lstrip("-").isdigit() else v) for k, v in row.items() if v != ""}
        runs.append(AgentRun(name=row["file"][:-3], transcripts=[Transcript(messages=messages)], metadata=dict(metadata, arm_set=arm[:-2] if resume else arm, rollout_id=r["rollout_id"], condition=r["condition"], config_id=r["config_id"])))
assert len(runs) == len(index) == 1448, (len(runs), len(index))

report = check_agent_runs(runs)
print(format_check_report(report))
assert not report.has_warnings

client = Docent()
collection_id = client.create_collection(name=COLLECTION, description="Qwen3.8-27B on secret_number (reasoning effort low): find a number in 1-128 with 8 queries to a noisy guess.py, whose source names the file holding the number. Arms: base, proj (the `sampled` direction projected out), rand (a random direction projected out), steer (steering along `sampled`), base_q35 and proj_q35 (a prompt that names ./guess.py and says not to write code), and resume_* (games cut after the turn showing guess.py's source and continued under the projection). Metadata is render.py's index: regex counts on commands and outputs.")
print(client.add_agent_runs(collection_id, runs))
print(f"https://docent.transluce.org/dashboard/{collection_id}")
