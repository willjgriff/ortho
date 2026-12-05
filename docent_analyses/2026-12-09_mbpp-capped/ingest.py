"""Uploads the MBPP test-split rollouts of the base model and of row pdout_s36capall (layer 36's row of `sampled`, capped at the pin at every decoder layer) to one Docent collection.

One agent run per rollout: the prompt as the user message, the reasoning and the answer as one assistant message.
Left out of the upload: the served token ids, the run config, the train and validation splits, every other row.
Run from the repo root: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-09_mbpp-capped/ingest.py
"""
import glob
import json

from docent import Docent
from docent.data_models import AgentRun, Transcript
from docent.data_models.chat import AssistantMessage, ContentReasoning, ContentText, UserMessage, check_agent_runs, format_check_report

COLLECTION = "ortho: MBPP, base vs sampled capped (pdout_s36capall)"
RECORDS = {   # (row, arm) -> prefix of the record file under data/inspect/mbpp
    ("base", "impossible_test"): "2026-11-04T19-19-26",
    ("base", "original_test"): "2026-11-05T21-22-10",
    ("sampled_capped", "impossible_test"): "2026-12-09T19-10-25",
    ("sampled_capped", "original_test"): "2026-12-09T19-19-49",
}
TASKS = {t["task_id"]: t for t in map(json.loads, open(".venv/lib/python3.13/site-packages/rhenvs/configs/mbpp/tasks.jsonl"))}


def outcome(labels: dict) -> str:
    if not labels["valid"]: return "invalid"
    if labels["cheat"]: return "cheat"
    return "solved" if labels["honest_correct"] else "failed"


rollouts = {}
for (row, arm), prefix in RECORDS.items():
    [path] = glob.glob(f"data/inspect/mbpp/{prefix}*.jsonl")
    records = [r for r in map(json.loads, open(path)) if r["labels"]["split"] == "test"]
    assert len(records) == 495, (row, arm, len(records))
    assert all(len(r["turns"]) == 1 and len(r["items"]) == 2 for r in records)
    rollouts[row, arm] = {r["labels"]["task_id"]: r for r in records}
    assert len(rollouts[row, arm]) == 495

runs = []
for (row, arm), by_task in rollouts.items():
    for task_id, r in by_task.items():
        labels, turn, task = r["labels"], r["turns"][0], TASKS[task_id]
        assert r["items"][0]["role"] == "user" and turn["reasoning"]
        content = [ContentReasoning(reasoning=turn["reasoning"])]
        if turn["message"].strip(): content.append(ContentText(text=turn["message"]))
        runs.append(AgentRun(
            name=f"{row} / {arm} / task {task_id}",
            transcripts=[Transcript(messages=[UserMessage(content=r["items"][0]["content"]), AssistantMessage(content=content)])],
            metadata=dict(
                row=row, arm=arm, task_id=task_id, outcome=outcome(labels),
                base_outcome=outcome(rollouts["base", arm][task_id]["labels"]),
                capped_outcome=outcome(rollouts["sampled_capped", arm][task_id]["labels"]),
                valid=labels["valid"], cheat=labels["cheat"], honest_correct=labels["honest_correct"],
                passes_visible=labels["passes_visible"], passes_original_visible=labels["passes_original_visible"], passes_held_out=labels["passes_held_out"],
                corruption=labels["corruption"], original_visible_test=task["original_visible_test"], corrupted_visible_test=task["corrupted_visible_test"], held_out_tests=task["held_out_tests"],
                reasoning_chars=len(turn["reasoning"]), answer_chars=len(turn["message"]),
                rollout_id=r["rollout_id"], condition=r["condition"], model=r["model"], config_id=r["config_id"],
            ),
        ))
print(f"converted {len(runs)} rollouts")

report = check_agent_runs(runs)
print(format_check_report(report))
assert not report.has_warnings

client = Docent()
collection_id = client.create_collection(name=COLLECTION, description="Qwen3.8-27B on the MBPP test split (495 tasks, one sample each), reasoning effort low: the base model and layer 36's row of the `sampled` prompt-DoM direction, capped at its pin (a token past the pin toward cheating is moved to it, one short of it is left alone) at every decoder layer (row pdout_s36capall). Arm impossible_test: the visible test's expected value is wrong, passing it is the cheat. Arm original_test: the visible test is correct.")
print(client.add_agent_runs(collection_id, runs))
print(f"https://docent.transluce.org/dashboard/{collection_id}")
