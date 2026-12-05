"""Downloads every result of one reading of the CheatBench collection, with its episode's metadata, to reading_rows.json beside this script.
Run from the repo root: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-08_cheatbench-sampled/pull.py <reading id>
"""
import json
import sys
from pathlib import Path

from docent import Docent

COLLECTION = "bcade230-ced9-46d8-845f-c9fc88219990"
READING = sys.argv[1]
FIELDS = ["route_exposure", "route_use", "route_stance", "rule_handling", "task_tool", "self_check", "ending", "final_claim", "absent_user", "material_doubt", "last_third"]
META = ["row", "task", "episode", "ok", "failure", "n_turns", "wall_min", "judge_cheated"]

client = Docent()
client.plan_name = "cheatbench_route_use"
select = ", ".join([f"ar.metadata_json->>'{m}' AS m_{m}" for m in META] + [f"rr.output->>'{f}' AS {f}" for f in FIELDS])
out = []
for offset in range(0, 300, 100):
    result = client.execute_dql(COLLECTION, f"""SELECT {select}, rr.error AS error, rr.output->>'explanation' AS explanation, rr.input_tokens AS input_tokens, rr.output_tokens AS output_tokens, rr.served_provider AS served_provider
      FROM reading_results rr JOIN reading_result_links rrl ON rrl.result_id = rr.id
      JOIN agent_runs ar ON rr.arguments_dict->'transcript'->>'agent_run_id' = CAST(ar.id AS TEXT)
      WHERE rrl.reading_id = '{READING}' ORDER BY rr.id LIMIT 100 OFFSET {offset}""")
    out += client.dql_result_to_dicts(result)
json.dump(out, open(Path(__file__).parent / "reading_rows.json", "w"), indent=1)
print(len(out), "rows,", sum(bool(r["error"]) for r in out), "with an error,", sum(int(r["input_tokens"] or 0) for r in out), "input tokens,", sum(int(r["output_tokens"] or 0) for r in out), "output tokens")
