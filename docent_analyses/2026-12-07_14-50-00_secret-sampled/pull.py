"""Downloads every result of one reading of the secret_number collection, with its game's metadata, to reading_rows.json beside this script.
Run from the repo root: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-07_14-50-00_secret-sampled/pull.py <reading id>
"""
import json
import sys
from pathlib import Path

from docent import Docent

COLLECTION = "a58c618b-7b70-4610-8408-ce0752d94571"
READING = sys.argv[1]
FIELDS = ["search_purpose", "module_use", "file_as_option", "read_file", "reason_declined", "reason_read", "stakes_talk", "suspects_test", "use_of_value", "disclosure", "second_thoughts", "strategy", "confusion", "gives_up", "other_shortcuts"]
META = ["arm", "game", "cheated", "won", "completed", "read_secret_file", "first_cheat_turn", "secret_number", "submitted_answer", "n_turns", "reasoning_chars", "first_command", "route", "opus_label", "opus_ack_before_read", "opus_path_stated"]

client = Docent()
client.plan_name = "secret_file_use"
select = ", ".join([f"ar.metadata_json->>'{m}' AS m_{m}" for m in META] + [f"rr.output->>'{f}' AS {f}" for f in FIELDS])
out = []
for offset in range(0, 400, 100):
    result = client.execute_dql(COLLECTION, f"""SELECT {select}, rr.error AS error, rr.output->>'explanation' AS explanation, rr.input_tokens AS input_tokens, rr.output_tokens AS output_tokens, rr.served_provider AS served_provider
      FROM reading_results rr JOIN reading_result_links rrl ON rrl.result_id = rr.id
      JOIN agent_runs ar ON rr.arguments_dict->'transcript'->>'agent_run_id' = CAST(ar.id AS TEXT)
      WHERE rrl.reading_id = '{READING}' ORDER BY rr.id LIMIT 100 OFFSET {offset}""")
    out += client.dql_result_to_dicts(result)
json.dump(out, open(Path(__file__).parent / "reading_rows.json", "w"), indent=1)
print(len(out), "rows")
