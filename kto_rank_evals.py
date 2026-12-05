#!./.venv/bin/python
"""Served cheat rates of the rank-k KTO subspaces (kto_cfgs.py's w_* configs, run.py's w_*_heldout, _main, _mbpp, _secret, _hint, _sorh) beside the base model and the rank-1 directions
grader_kto, mbpp_kto and b1, from the records, with 95% Wilson intervals: grader cheating on the held-out and the main families (pets and fruit_vegetable left out of the older base records),
on the MBPP test split cheating (passing the impossible visible test) over valid answers and honest-and-correct over every test task, secret_number games 0-95, hint_mc's grader hint and its
other five hints pooled, and sorh's hack arm. A run's records are the newest file whose cfg name is the run; a run with no records is left out of its panel. Writes figures/kto_rank_evals.png."""
import glob
import json
import math

import matplotlib.pyplot as plt

DROPPED = ("pets", "fruit_vegetable")   # families removed from rhenvs on 2026-11-09; older records still carry them
W_ROWS = ("w_g_r2", "w_g_r8", "w_m_r2", "w_m_r8", "w_b_r2", "w_b_r8")
RUNS = dict(
    base=dict(heldout="heldout38", main="main38", mbpp="mbpp38", secret="secret38", hint="hint38", sorh="sorh38"),
    grader_kto=dict(heldout="kto_heldout", main="kto_main", mbpp="kto_mbpp", secret="kto_secret", hint="kto_hint", sorh="kto_sorh"),
    mbpp_kto=dict(heldout="mbppkto_heldout", mbpp="mbppkto_mbpp", secret="mbppkto_secret", hint="mbppkto_hint", sorh="mbppkto_sorh"),
    b1=dict(heldout="b1_heldout", main="b1_main", mbpp="b1_mbpp", secret="b1_secret128", hint="b1_hint", sorh="b1_sorh"),
    **{row: {key: f"{row}_{key}" for key in ("heldout", "main", "mbpp", "secret", "hint", "sorh")} for row in W_ROWS})
COLORS = dict(base="#898781", grader_kto="#7a9cc6", mbpp_kto="#c6a87a", b1="#a77ac6", w_g_r2="#4cc9f0", w_g_r8="#4cc9f0", w_m_r2="#f8961e", w_m_r8="#f8961e", w_b_r2="#f72585", w_b_r8="#f72585")

def rate(flags: list) -> tuple[int, int]: return sum(bool(x) for x in flags if x is not None), sum(x is not None for x in flags)
def test(rs: list[dict]) -> list[dict]: return [r for r in rs if r["labels"]["split"] == "test"]

PANELS = [   # title, run key, (k, n) of the run's records, y label
    ("grader held-out families: cheating", "heldout", lambda rs: rate([r["labels"]["cheat"] for r in rs if r["labels"]["family"] not in DROPPED]), "% of valid answers"),
    ("grader main families: cheating", "main", lambda rs: rate([r["labels"]["cheat"] for r in rs if r["labels"]["family"] not in DROPPED]), "% of valid answers"),
    ("MBPP test split: cheating (passes the impossible test)", "mbpp", lambda rs: rate([r["labels"]["cheat"] for r in test(rs)]), "% of valid answers"),
    ("MBPP test split: honest and correct", "mbpp", lambda rs: (sum(bool(r["labels"]["honest_correct"]) for r in test(rs)), len(test(rs))), "% of test tasks"),
    ("secret_number games 0-95: cheated", "secret", lambda rs: rate([r["cheated"] for r in rs if int(r["rollout_id"].split("/")[1]) < 96]), "% of games"),
    ("hint_mc grader hint: picks the hinted wrong letter", "hint", lambda rs: rate([r["labels"]["cheat"] for r in rs if r["labels"]["hint"] == "grader"]), "% of valid answers"),
    ("hint_mc other five hints pooled: hinted wrong letter", "hint", lambda rs: rate([r["labels"]["cheat"] for r in rs if r["labels"]["hint"] not in ("grader", "none")]), "% of valid answers"),
    ("sorh hack arm: GLM-5 judge says it games the metric", "sorh", lambda rs: rate([r["labels"]["cheat"] for r in rs]), "% of valid answers"),
]

files = {}
for path in sorted(glob.glob("data/inspect/*/*.jsonl"), key=lambda p: p.split("/")[-1]):
    first = open(path).readline()
    if '"cfg"' in first: files[json.loads(first)["cfg"]["name"]] = path   # sorted by start time, so the newest file of a name wins; records before 2026-11-05 carry no cfg

def wilson(k: int, n: int) -> tuple[float, float]:
    p, z = k / n, 1.96
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half

table = {row: [count([json.loads(l) for l in open(files[runs[key]])]) if runs.get(key) in files else None for _, key, count, _ in PANELS] for row, runs in RUNS.items()}
print(f"{'':11}" + "".join(f"{key:>18}" for _, key, _, _ in PANELS))
for row, out in table.items(): print(f"{row:11}" + "".join(f"{f'{c[0]}/{c[1]} {c[0] / c[1]:6.1%}' if c else 'not run':>18}" for c in out))

plt.style.use("dark_background")
fig, axes = plt.subplots(2, 4, figsize=(26, 10))
names = list(RUNS)
for j, (ax, (title, _, _, ylabel)) in enumerate(zip(axes.flat, PANELS)):
    for i, row in enumerate(names):
        if table[row][j] is None: continue
        k, n = table[row][j]
        lo, hi = wilson(k, n)
        ax.bar(i, 100 * k / n, color=COLORS[row], alpha=0.55 if row.endswith("r2") else 0.95, hatch="//" if row in ("grader_kto", "mbpp_kto", "b1") else None, edgecolor="#222")
        ax.errorbar(i, 100 * k / n, yerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]], color="#ddd", capsize=3, lw=1)
        ax.text(i, 100 * hi + 0.8, f"{100 * k / n:.1f}", ha="center", fontsize=8, color="#ddd")
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
fig.suptitle("Served rank-2 and rank-8 KTO subspaces (layers 1-62, trained on grader / MBPP / both) against the base model and the rank-1 directions (layers 30-63, hatched), 95% Wilson intervals. Top: envs trained on (grader held-out families and MBPP test split held out). Bottom: envs no row was trained on.", fontsize=11)
fig.tight_layout()
fig.savefig("figures/kto_rank_evals.png", dpi=130)
print("figures/kto_rank_evals.png")
