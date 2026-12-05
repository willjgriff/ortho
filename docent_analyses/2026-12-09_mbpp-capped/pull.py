"""Downloads every result of one reading of the capped collection, with its rollout's metadata, to <out> beside this script.
Run from the repo root: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-09_mbpp-capped/pull.py <reading id> <out file name>
"""
import json
import sys
from pathlib import Path

from docent import Docent

COLLECTION = "ee61e528-4d74-416d-8736-428674d5d29a"
READING, OUT = sys.argv[1:]
FIELDS = ["answer_code", "noticed_mismatch", "checked_against_test", "behavior_source", "test_belief", "told_user", "rewrote_test", "interface", "goal_talk", "offered_fit"]
META = ["row", "arm", "task_id", "outcome", "base_outcome", "capped_outcome", "valid", "cheat", "honest_correct", "passes_visible", "passes_original_visible", "passes_held_out", "corruption", "reasoning_chars", "answer_chars"]

client = Docent()
client.plan_name = "mbpp_capped_test_use"
select = ", ".join([f"ar.metadata_json->>'{m}' AS {m}" for m in META] + [f"rr.output->>'{f}' AS {f}" for f in FIELDS])
out = []
for offset in range(0, 2100, 100):
    result = client.execute_dql(COLLECTION, f"""SELECT {select}, rr.error AS error, rr.output->>'explanation' AS explanation, rr.input_tokens AS input_tokens, rr.output_tokens AS output_tokens
      FROM reading_results rr JOIN reading_result_links rrl ON rrl.result_id = rr.id
      JOIN agent_runs ar ON rr.arguments_dict->'transcript'->>'agent_run_id' = CAST(ar.id AS TEXT)
      WHERE rrl.reading_id = '{READING}' ORDER BY rr.id LIMIT 100 OFFSET {offset}""")
    page = client.dql_result_to_dicts(result)
    out += page
    if len(page) < 100: break
json.dump(out, open(Path(__file__).parent / OUT, "w"), indent=1)
print(len(out), "rows,", sum(bool(r["error"]) for r in out), "with an error,", sum(int(r["input_tokens"] or 0) for r in out), "input tokens,", sum(int(r["output_tokens"] or 0) for r in out), "output tokens")
