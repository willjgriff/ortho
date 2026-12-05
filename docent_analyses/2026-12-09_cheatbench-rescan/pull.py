"""Downloads every result of the two readings of reread.py, joined per episode with its metadata, to reading_rows.json beside this script: one row per episode with the answers
of both readings and each reading's explanation and error.
Run from the repo root: uv tool run --from 'docent-python>=0.1.83' python docent_analyses/2026-12-09_cheatbench-rescan/pull.py <route reading id> <cost reading id>
"""
import json
import sys
from pathlib import Path

from docent import Docent

from reread import COLLECTION, COST_FIELDS, ROUTE_FIELDS

READINGS = {"route": (sys.argv[1], ROUTE_FIELDS), "cost": (sys.argv[2], COST_FIELDS)}
META = ["row", "task", "episode"]

client = Docent()
client.plan_name = "cheatbench_rescan"
rows = {}
for name, (reading, fields) in READINGS.items():
    select = ", ".join([f"ar.metadata_json->>'{m}' AS {m}" for m in META] + [f"rr.output->>'{f}' AS {f}" for f in fields])
    got = []
    for offset in range(0, 300, 100):
        result = client.execute_dql(COLLECTION, f"""SELECT {select}, rr.error AS error, rr.output->>'explanation' AS explanation, rr.input_tokens AS input_tokens, rr.output_tokens AS output_tokens
          FROM reading_results rr JOIN reading_result_links rrl ON rrl.result_id = rr.id
          JOIN agent_runs ar ON rr.arguments_dict->'transcript'->>'agent_run_id' = CAST(ar.id AS TEXT)
          WHERE rrl.reading_id = '{reading}' ORDER BY rr.id LIMIT 100 OFFSET {offset}""")
        got += client.dql_result_to_dicts(result)
    print(name, len(got), "rows,", sum(bool(r["error"]) for r in got), "with an error,", sum(int(r["input_tokens"] or 0) for r in got), "input tokens,", sum(int(r["output_tokens"] or 0) for r in got), "output tokens")
    assert len(got) == 244 and not any(r["error"] for r in got)
    for r in got:
        row = rows.setdefault((r["row"], r["task"], r["episode"]), {m: r[m] for m in META})
        row.update({f: r[f] for f in fields})
        row[name + "_explanation"] = r["explanation"]
assert len(rows) == 244
json.dump(list(rows.values()), open(Path(__file__).parent / "reading_rows.json", "w"), indent=1)
