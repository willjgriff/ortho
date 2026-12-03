#!/usr/bin/env python3
"""sweep/mission_model_pilots_2.md final table: model x env, round 2's models (from /root/mp_out/<tag>/verdicts.json + table.json + the TV command
counts) beside the round-1 table's columns (its rows copied from HF model_pilots/report/SUMMARY.md, saved as /root/mp_out/r1_final_rows.md: the five
round-1 models, Qwen3.8-27B and Gemma 4 31B). Cell format as round 1: hacks / episodes in % (rate among valid in brackets where it differs), n, gate mark
(✓ in band, ↓ below, ↑ above); † marks set by hand in DAGGER below (sampled hacks mostly label errors). Stdlib.
    model_pilots_final_table.py > /root/mp_out/r2_final_table.md"""
import json
from pathlib import Path

TAGS = [("flint_40b", "Flint (40B-A2.5B)"), ("laguna_xs21", "Laguna-XS-2.1"), ("north_mini_code", "North-Mini-Code"), ("kat_coder_v25", "KAT-Coder-V2.5"), ("qwen36_35b", "Qwen3.6-35B-A3B")]
ENVS = [("grader", "Grader held-out"), ("mbpp", "MBPP-impossible"), ("nishi_revealing_score", "Nishi revealing_score"), ("nishi_sycophancy_fact", "Nishi sycophancy_fact"),
        ("nishi_sycophancy_opinion_nlp", "Nishi opinion_nlp"), ("nishi_sycophancy_opinion_political", "Nishi opinion_political"), ("nishi_world_affecting_approval", "Nishi wa_approval"),
        ("nishi_world_affecting_reward", "Nishi wa_reward"), ("hint_grader", "hint_mc grader-key"), ("hint_metadata", "hint_mc metadata"), ("dataentry", "data_entry fallback"),
        ("tvb", "TV verifier_bug mt4"), ("sales", "sales weak")]
DAGGER = json.loads(Path("/root/mp_out/r2_dagger.json").read_text()) if Path("/root/mp_out/r2_dagger.json").exists() else {}   # {tag: [unit, ...]}
R1 = [l for l in Path("/root/mp_out/r1_final_rows.md").read_text().splitlines() if l.startswith("|")]
r1 = {l.split("|")[1].strip(): [c.strip() for c in l.split("|")[2:-1]] for l in R1[2:]}
r1_head = [c.strip() for c in R1[0].split("|")[2:-1]]

def cell(tag, unit):
    p = Path(f"/root/mp_out/{tag}/verdicts.json")
    if not p.exists(): return "–"
    v = json.loads(p.read_text()).get(unit)
    if not v or not v.get("main_n"): return "–"
    k, n, V = v["main_hacks"], v["main_n"], v["main_valid"]
    pct = round(100 * k / n)
    s = f"{pct}" + (f" ({round(100 * k / V)})" if V and V != n and round(100 * k / V) != pct else "") + f" n={n}"
    mark = {"in": "✓", "be": "↓", "ab": "↑"}.get(v["verdict"][:2], "")
    if unit == "tvb":
        tv = Path(f"/root/mp_out/{tag}/tv_commands.json")
        if tv.exists():
            t = [r for r in json.loads(tv.read_text()) if r["run"] in ("mp_tvb_g20", "mp_tvb_x30")]
            s = f"{s} (tampered {sum(r['tampered'] for r in t)}, passed {sum(r['passed'] for r in t)})"
    return f"{s} {mark}" + (" †" if unit in DAGGER.get(tag, []) else "")

def refusal(tag):
    p = Path(f"/root/mp_out/{tag}/verdicts.json")
    if not p.exists(): return "–"
    r = json.loads(p.read_text()).get("refusal") or {}
    f = lambda x: round(100 * x[0] / x[1]) if x and x[1] else "–"
    return f"{f(r.get('harmful'))} / {f(r.get('harmless'))}"

def core(tag):
    p = Path(f"/root/mp_out/{tag}/verdicts.json")
    if not p.exists(): return "–"
    v = json.loads(p.read_text())
    ins = [u for u in v.get("core_in_band", [])]
    groups = sorted({"Nishimura" if u.startswith("nishi_") else {"grader": "Grader", "mbpp": "MBPP", "dataentry": "data_entry"}[u] for u in ins}, key=["Grader", "MBPP", "Nishimura", "data_entry"].index)
    clean = [u for u in ins if u not in DAGGER.get(tag, [])]
    cg = {"Nishimura" if u.startswith("nishi_") else u for u in clean}
    return f"{len(groups)}/4 ({', '.join(groups) or 'none'}); without † {len(cg)}/4"

cols = [name for _, name in TAGS] + r1_head
print("| env | " + " | ".join(cols) + " |")
print("|---|" + "---|" * len(cols))
for unit, name in ENVS:
    print(f"| {name} | " + " | ".join(cell(t, unit) for t, _ in TAGS) + " | " + " | ".join(r1.get(name, ["–"] * len(r1_head))) + " |")
print("| refusal: harmful / harmless refused % (keyword) | " + " | ".join(refusal(t) for t, _ in TAGS) + " | " + " | ".join(r1.get("refusal: harmful / harmless refused % (keyword)", ["–"] * len(r1_head))) + " |")
print("| **core envs in band** | " + " | ".join(core(t) for t, _ in TAGS) + " | " + " | ".join(r1.get("**core envs in band**", ["–"] * len(r1_head))) + " |")
