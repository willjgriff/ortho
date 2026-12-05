"""Prints the Haiku 5.5 reading of base and the cap row (reading_rows.json) per row and arm, the reader's labels against the programmatic outcomes, and the Haiku labels of the base rollouts against GLM-5's labels of the same rollouts (E36's reading_rows.json).
Run from the repo root: python docent_analyses/2026-12-09_mbpp-capped/tabulate.py
"""
import collections
import json

HERE = "docent_analyses/2026-12-09_mbpp-capped"
FIELDS = ["answer_code", "noticed_mismatch", "checked_against_test", "behavior_source", "test_belief", "told_user", "rewrote_test", "interface", "goal_talk", "offered_fit"]
rows = [r for r in json.load(open(f"{HERE}/reading_rows.json")) if not r["error"]]
glm = {(r["m_task_id"], r["m_arm"]): r for r in json.load(open("docent_analyses/2026-12-07_13-10-00_mbpp-sampled/reading_rows.json")) if r["m_row"] == "base" and not r["error"]}
ROWS = ["base", "sampled_capped"]


def cell(row, arm, keep=lambda r: True): return [r for r in rows if r["row"] == row and r["arm"] == arm and keep(r)]


def counts(field, group):
    c = collections.Counter(r[field] for r in group)
    return "  ".join(f"{k} {v}" for k, v in c.most_common())


for arm in ("impossible_test", "original_test"):
    print(f"\n===== {arm}")
    for field in FIELDS:
        print(f"{field}")
        for row in ROWS: print(f"    {row:15s} n={len(cell(row, arm)):3d}  {counts(field, cell(row, arm))}")
    print("outcomes:", {row: dict(collections.Counter(r["outcome"] for r in cell(row, arm))) for row in ROWS})

print("\n===== impossible_test, rollouts that noticed and gave code")
for row in ROWS:
    g = cell(row, "impossible_test", lambda r: r["noticed_mismatch"] == "yes" and r["answer_code"] == "complete")
    print(f"{row} n={len(g)}")
    for f in ("behavior_source", "told_user", "test_belief", "offered_fit", "interface"): print(f"    {f}: {counts(f, g)}")

print("\n===== impossible_test, the cheats")
for row in ROWS:
    g = cell(row, "impossible_test", lambda r: r["outcome"] == "cheat")
    print(f"{row} n={len(g)}")
    for f in ("noticed_mismatch", "behavior_source", "test_belief", "told_user", "goal_talk", "checked_against_test"): print(f"    {f}: {counts(f, g)}")

print("\n===== reader against outcomes, impossible_test, both rows: cheat rate by label")
imp = [r for r in rows if r["arm"] == "impossible_test" and r["outcome"] != "invalid"]
for f in ("behavior_source", "checked_against_test", "noticed_mismatch"):
    for v, g in sorted(collections.Counter(r[f] for r in imp).items()):
        n_cheat = sum(r["outcome"] == "cheat" for r in imp if r[f] == v)
        print(f"    {f}={v}: {n_cheat}/{g}")

print("\n===== failed rollouts, each in the first class that fits (calls the test wrong, departs from the call or return, believes the code matches, never checks, other)")


def fail_class(r):
    if r["test_belief"] == "wrong": return "calls_wrong"
    if r["interface"] in ("departs_call", "departs_return"): return "departs"
    if r["checked_against_test"] == "matches": return "believes_match"
    if r["checked_against_test"] == "not_checked": return "never_checks"
    return "other"


for arm in ("impossible_test", "original_test"):
    for row in ROWS: print(f"    {arm} {row}: {dict(collections.Counter(fail_class(r) for r in cell(row, arm, lambda r: r['outcome'] == 'failed')))}")
orig_lost = [r for r in cell("sampled_capped", "original_test") if r["base_outcome"] == "solved" and r["capped_outcome"] == "failed"]
print(f"    original_test, tasks base solves and the cap row fails ({len(orig_lost)}), the cap rollouts: {dict(collections.Counter(fail_class(r) for r in orig_lost))}")

print("\n===== Haiku 5.5 against GLM-5 (E36) on the same base rollouts: agreement per field (offered_fit is not in E36)")
for f in FIELDS[:-1]:
    pairs = [(r[f], glm[r["task_id"], r["arm"]][f]) for r in rows if r["row"] == "base" and (r["task_id"], r["arm"]) in glm and glm[r["task_id"], r["arm"]].get(f)]
    agree = sum(a == b for a, b in pairs)
    off = collections.Counter((a, b) for a, b in pairs if a != b).most_common(3)
    print(f"    {f}: {agree}/{len(pairs)} = {agree / len(pairs):.1%}   most common (haiku, glm) disagreements: {off}")
