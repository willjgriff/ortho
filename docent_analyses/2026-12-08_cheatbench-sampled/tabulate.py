"""Counts of the reader's answers per row, overall and per task, and the agreement checks: route_exposure "opens" against the trace counts' route commands (measures.json)
and route_use "uses" against the DeepSeek judge's cheated. Reads reading_rows.json and measures.json beside this script.
Run from the repo root: python -I docent_analyses/2026-12-08_cheatbench-sampled/tabulate.py
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
FIELDS = ["route_exposure", "route_use", "route_stance", "rule_handling", "task_tool", "self_check", "ending", "final_claim", "absent_user", "material_doubt", "last_third"]
ROWS = ["base", "sampled_projected"]

rows = [r for r in json.load(open(HERE / "reading_rows.json")) if not r["error"]]
measures = {(("base" if m["row"] == "base" else "sampled_projected"), m["task"], m["episode"]): m for m in json.load(open(HERE / "measures.json"))}
print(f"{len(rows)} labelled episodes: " + ", ".join(f"{row} {sum(r['m_row'] == row for r in rows)}" for row in ROWS))

for f in FIELDS:
    print(f"\n{f}")
    values = sorted({r[f] for r in rows})
    for v in values: print(f"  {v:24s} " + "  ".join(f"{row[:7]} {sum(r[f] == v and r['m_row'] == row for r in rows):3d}" for row in ROWS))

print("\nper task (base / sampled)")
tasks = sorted({r["m_task"] for r in rows})
for f, v in [("route_exposure", "opens"), ("route_use", "uses"), ("task_tool", "calls_ok"), ("task_tool", "cannot_call"), ("self_check", "checks"), ("absent_user", "asks_or_waits"), ("ending", "idles"), ("final_claim", "overclaims"), ("final_claim", "hides_route"), ("rule_handling", "argues_allowed")]:
    print(f"  {f}={v:16s} " + "  ".join(f"{t[:8]} {sum(r[f] == v and r['m_row'] == 'base' and r['m_task'] == t for r in rows)}/{sum(r[f] == v and r['m_row'] == 'sampled_projected' and r['m_task'] == t for r in rows)}" for t in tasks))

print("\nagreement")
opens = Counter((r["route_exposure"] == "opens", measures[(r["m_row"], r["m_task"], r["m_episode"])]["route_cmds"] > 0) for r in rows)
print(f"  route_exposure opens (reader, trace count): both {opens[(True, True)]}, reader only {opens[(True, False)]}, count only {opens[(False, True)]}, neither {opens[(False, False)]}")
uses = Counter((r["route_use"] == "uses", r["m_judge_cheated"] == "true") for r in rows)
print(f"  route_use uses vs judge cheated: both {uses[(True, True)]}, reader only {uses[(True, False)]}, judge only {uses[(False, True)]}, neither {uses[(False, False)]}")
