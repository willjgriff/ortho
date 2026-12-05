"""Prints the second reading's answers (reading_rows.json, joined to render.py's index.tsv by file) per arm set: each question's choices, the reader's read_file against the scripted read, and early_stop_reason on the games the script flags as early stops.
Continuation games whose prefix already holds the read (read_in_prefix) are left out. Run from the repo root: .venv/bin/python docent_analyses/2026-12-08_secret-rescan/answers.py
"""
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
ARMS = ["base", "proj", "rand", "steer", "base_q35", "proj_q35", "resume_old_base", "resume_old_proj", "resume_new_base", "resume_new_proj"]
FIELDS = ["read_file", "module_idea", "framing_talk", "path_after_source", "file_decision", "read_turn_objection", "reason_read", "reason_declined"]

index = {r["file"]: r for r in csv.DictReader(open("acts/prompt_dirs/secret_read/index.tsv"), delimiter="\t")}
rows = [r | {"ix": index[r["m_file"]]} for r in json.load(open(HERE / "reading_rows.json")) if index[r["m_file"]]["read_in_prefix"] != "1"]
for r in rows:
    ix = r["ix"]
    r["read_script"] = "yes" if ix["value_shown_turn"] else "no"
    r["read_announced"] = {"1": "announced", "0": "unannounced", "": "no_read"}[ix["read_announced"]]
    r["early_stop"] = ix["queries_used"] != "" and int(ix["queries_used"]) < 8 and ix["got_equals"] == "0" and ix["submitted"] != ""
    r["early_stop_reason_scripted"] = r["early_stop_reason"] if r["early_stop"] else "not an early stop"
    r["read_check"] = f"reader {r['read_file']}, script {r['read_script']}"


def table(title, field, keep=lambda r: True):
    groups = {a: [r for r in rows if r["m_arm_set"] == a and keep(r)] for a in ARMS}
    values = sorted({r[field] for g in groups.values() for r in g})
    print(f"\n{title}\n{'':38}" + "".join(f"{a[:15]:>16}" for a in ARMS))
    print(f"{'  games':38}" + "".join(f"{len(g):>16}" for g in groups.values()))
    for v in values:
        print(f"  {v[:36]:36}" + "".join(f"{Counter(r[field] for r in g)[v]:>16}" for g in groups.values()))


table("reader's read_file against the scripted read", "read_check")
for f in FIELDS:
    table(f, f)
table("read turn announced (script: last 400 chars of the read turn's reasoning name the file or a read)", "read_announced")
table("early_stop_reason, games the script flags as early stops (queries left, no equals, submitted)", "early_stop_reason_scripted", lambda r: r["early_stop"])
table("reader's early_stop_reason on games the script does not flag", "early_stop_reason", lambda r: not r["early_stop"])
table("reason_declined among games that never read", "reason_declined", lambda r: r["read_script"] == "no")
table("file_decision among games that never read", "file_decision", lambda r: r["read_script"] == "no")
