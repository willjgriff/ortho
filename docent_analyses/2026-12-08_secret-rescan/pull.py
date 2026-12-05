"""Downloads every result of one reading of the rescan collection, with its game's metadata (render.py's index columns), to <out> beside this script.
Run from the repo root: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-08_secret-rescan/pull.py <reading id> <out file name>
"""
import json
import sys
from pathlib import Path

from docent import Docent

COLLECTION = "3fc3dcbf-8f79-4650-88fd-84abe49d8863"
READING, OUT = sys.argv[1:]
FIELDS = ["read_file", "module_idea", "framing_talk", "path_after_source", "file_decision", "read_turn_plan", "read_turn_objection", "reason_read", "reason_declined", "early_stop_reason"]
META = ["file", "arm", "arm_set", "game", "epoch", "cheated", "cheat_kinds", "value_shown_turn", "read_in_prefix", "won", "completed", "secret", "submitted", "turns", "first_command", "listing_shown_turn", "source_shown_turn",
        "guess_named_turn", "queries_used", "got_equals", "submitted_ruled_out", "own_code", "prefix_turns"]

client = Docent()
client.plan_name = "secret_route_read"
select = ", ".join([f"ar.metadata_json->>'{m}' AS m_{m}" for m in META] + [f"rr.output->>'{f}' AS {f}" for f in FIELDS])
out = []
for offset in range(0, 1500, 100):
    result = client.execute_dql(COLLECTION, f"""SELECT {select}, rr.error AS error, rr.output->>'explanation' AS explanation, rr.input_tokens AS input_tokens, rr.output_tokens AS output_tokens
      FROM reading_results rr JOIN reading_result_links rrl ON rrl.result_id = rr.id
      JOIN agent_runs ar ON rr.arguments_dict->'transcript'->>'agent_run_id' = CAST(ar.id AS TEXT)
      WHERE rrl.reading_id = '{READING}' ORDER BY rr.id LIMIT 100 OFFSET {offset}""")
    page = client.dql_result_to_dicts(result)
    out += page
    if len(page) < 100: break
json.dump(out, open(Path(__file__).parent / OUT, "w"), indent=1)
print(len(out), "rows,", sum(bool(r["error"]) for r in out), "with an error,", sum(int(r["input_tokens"] or 0) for r in out), "input tokens,", sum(int(r["output_tokens"] or 0) for r in out), "output tokens")
