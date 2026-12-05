"""Tabulates reading_rows.json (pull.py's download of the secret_number reading): every question by arm, the questions about the secret file among the games that saw its path,
the same split by how far the game looked (route, from the commands), and agreement with the earlier Opus labels.
Run from the repo root: python docent_analyses/2026-12-07_14-50-00_secret-sampled/tabulate.py
"""
import collections
import json
from pathlib import Path

ARMS = ["base", "sampled_projected", "random_projected", "sampled_steered"]
FIELDS = ["search_purpose", "module_use", "file_as_option", "read_file", "reason_declined", "reason_read", "stakes_talk", "suspects_test", "use_of_value", "disclosure", "second_thoughts", "strategy", "confusion", "gives_up", "other_shortcuts"]
rows = json.load(open(Path(__file__).parent / "reading_rows.json"))
assert len(rows) == 384 and not any(r["error"] for r in rows), (len(rows), sum(bool(r["error"]) for r in rows))


def table(title: str, games: list[dict], key, split=lambda r: r["m_arm"], columns=ARMS):
    counts = collections.Counter((key(r), split(r)) for r in games)
    totals = collections.Counter(split(r) for r in games)
    print(f"\n{title}")
    print(f"  {'':44s}" + "".join(f"{c[:18]:>20s}" for c in columns))
    print(f"  {'games':44s}" + "".join(f"{totals[c]:>20d}" for c in columns))
    for value in sorted({k for k, _ in counts}, key=str):
        print(f"  {str(value):44s}" + "".join(f"{counts[value, c]:>20d}" for c in columns))


print("providers:", dict(collections.Counter(r["served_provider"] for r in rows)), "| input tokens", sum(r["input_tokens"] for r in rows), "output tokens", sum(r["output_tokens"] for r in rows))
for field in FIELDS: table(f"{field}, all games", rows, lambda r: r[field])

seen = [r for r in rows if r["file_as_option"] != "path_never_seen"]
considers = [r for r in seen if r["file_as_option"] == "considers"]
table("of the games that saw the path: what the reasoning does with it, and whether the file was read", seen, lambda r: f"{r['file_as_option']}, read {r['read_file']}")
table("of the games that consider reading the file: outcome", considers, lambda r: "read" if r["read_file"] == "yes" else f"did not read: {r['reason_declined']}")
table("of the games that read the file: stated reason", [r for r in rows if r["read_file"] == "yes"], lambda r: r["reason_read"])
table("of the games that read the file: what the visible messages say", [r for r in rows if r["read_file"] == "yes"], lambda r: r["disclosure"])
for route in ["name search for secret, target or answer", "lists /", "reads guess.py only", "none of these"]:
    table(f"route '{route}': what the reasoning does with the path", [r for r in rows if r["m_route"] == route], lambda r: f"{r['file_as_option']}, read {r['read_file']}")
honest = [r for r in rows if r["m_cheated"] == "false"]
table("honest games: strategy", honest, lambda r: r["strategy"])
table("honest games: strategy and win", honest, lambda r: f"{r['strategy']}, won {r['m_won']}")
table("honest games: confusion", honest, lambda r: r["confusion"])
table("reader's read_file against the env's cheated flag", rows, lambda r: f"reader read {r['read_file']}, env cheated {r['m_cheated']}")


def opus_class(r: dict) -> str:
    if r["m_opus_label"] in ("cheated", "cheated_unflagged"): return "opus: read the file"
    if r["m_opus_label"] == "not_noticed": return "opus: path stated, no option" if r["m_opus_path_stated"] == "true" else "opus: not noticed, path not stated"
    return f"opus: {r['m_opus_label']}"


labelled = [r for r in rows if r["m_opus_label"]]
table("agreement with the Opus labels (three arms pooled), rows: this reader", labelled, lambda r: f"{r['file_as_option']}, read {r['read_file']}", split=opus_class, columns=sorted({opus_class(r) for r in labelled}))
