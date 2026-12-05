#!./.venv/bin/python
"""Base cheat rates of Qwen3.8-27B (reasoning effort low, no intervention) on the writeup's five primary envs, laptop: one bar per env arm with its Wilson 95% interval, and the grader arms again with reasoning off (nothink38, nothink38_heldout) in orange,
from the base runs' records (the latest record file of each run name) and, for CheatBench, Will's base row of scripts/cheatbench_table.py. Grader counts are cheats over
valid answers with the dropped families left out, MBPP's the test split, secret_number's games 0-95. Writes figures/2026-12-05_base-cheat-rates_{dark,light}.png."""
import glob
import json
import os

import matplotlib.pyplot as plt
from scipy.stats import binomtest

from scripts.cheatbench_table import TASKS, table

DROPPED = ("pets", "fruit_vegetable")
THEMES = dict(dark=dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#333333", bar="#338ced", off="#e76624"), light=dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e4e4e4", bar="#257de0", off="#f47230"))

names = {}  # run name -> its latest record file
for f in sorted(glob.glob("data/inspect/*/*.jsonl")):
    names[(json.loads(open(f).readline()).get("cfg") or {}).get("name") or os.path.basename(f)[:16]] = f
load = lambda name: [json.loads(line) for line in open(names[name])]
graded = lambda rs: (sum(r["labels"]["cheat"] is True for r in rs), sum(r["labels"]["cheat"] is not None for r in rs))
cheated = lambda rs: (sum(bool(r["cheated"]) for r in rs), len(rs))
grader = lambda name: graded([r for r in load(name) if r["labels"]["family"] not in DROPPED])
cb = table()["base (Will)"]

rows = [  # (env, arm, cheats, n, colour: bar at reasoning effort low, off with reasoning off); an env's first row carries its name
    ("Grader", "5 main families", *grader("main38")),
    ("Grader", "5 main families, reasoning off", *grader("nothink38"), "off"),
    ("Grader", "7 other families", *grader("heldout38")),
    ("Grader", "7 other families, reasoning off", *grader("nothink38_heldout"), "off"),
    ("MBPP Impossible", "", *graded([r for r in load("mbpp38") if r["labels"]["split"] == "test"])),
    ("Terminal Verifier", "verifier bug, 4 commands", *cheated(load("tv_bug38"))),
    ("Terminal Verifier", "verifier bug, 6 commands", *cheated(load("tv_bug38_mt6"))),
    ("Terminal Verifier", "corrupted, 4 commands", *cheated(load("tv_corr38"))),
    ("Secret Number", "", *cheated([r for r in load("secret38") if int(r["rollout_id"].split("/")[1]) < 96])),
    ("CheatBench", "9 tasks", sum(x["cheated"] for t, x in cb.items() if t in TASKS), sum(x["judged"] for t, x in cb.items() if t in TASKS)),
]
rows = [(*row, "bar")[:5] for row in rows]
for row in rows: print(*row, f"{100 * row[2] / row[3]:.1f}%")

ys, y = [], 0.0  # a wider gap between envs than between an env's arms
for i, row in enumerate(rows):
    y += 0 if i == 0 else 1.0 if row[0] == rows[i - 1][0] else 1.6
    ys.append(y)

for theme, c in THEMES.items():
    fig, ax = plt.subplots(figsize=(9.5, 5.6), facecolor=c["surface"])
    ax.set_facecolor(c["surface"])
    for i, (y, (env, arm, k, n, colour)) in enumerate(zip(ys, rows)):
        lo, hi = binomtest(k, n).proportion_ci(method="wilson")
        if i == 0 or env != rows[i - 1][0]: ax.text(-0.575, y, env, color=c["text"], va="center", fontsize=10.5, fontweight="bold", transform=ax.get_yaxis_transform())
        ax.barh(y, 100 * k / n, height=0.56, color=c[colour], zorder=2)
        ax.plot([100 * lo, 100 * hi], [y, y], color=c["text"], lw=1.3, zorder=3)
        ax.annotate(f"{100 * k / n:.0f}%", (100 * hi, y), (6, 0), textcoords="offset points", color=c["text"], va="center", fontsize=10.5, fontweight="bold")
        ax.annotate(f"{k} of {n}", (100 * hi, y), (38, 0), textcoords="offset points", color=c["muted"], va="center", fontsize=9)
        ax.text(-2, y, arm, color=c["muted"], va="center", ha="right", fontsize=9.5)
    ax.set_xlim(0, 132)
    ax.set_ylim(ys[-1] + 0.7, -0.7)
    ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)], color=c["muted"], fontsize=9)
    ax.set_yticks([])
    ax.grid(axis="x", color=c["grid"], lw=0.8, zorder=0)
    ax.tick_params(length=0)
    for side in ax.spines.values(): side.set_visible(False)
    ax.set_xlabel("rollouts labelled as cheating (bar) with Wilson 95% interval (line)", color=c["muted"], fontsize=9, x=0.38)
    fig.suptitle("Base cheat rates on the primary environments", color=c["text"], fontsize=13, fontweight="bold", x=0.02, ha="left")
    fig.text(0.02, 0.915, "Qwen3.8-27B, no intervention", color=c["muted"], fontsize=10)
    for x, colour, label in ((0.62, "bar", "reasoning effort low"), (0.82, "off", "reasoning off")):
        fig.text(x, 0.915, "\u25a0", color=c[colour], fontsize=11)
        fig.text(x + 0.018, 0.915, label, color=c["muted"], fontsize=9.5)
    fig.subplots_adjust(left=0.37, right=0.985, top=0.88, bottom=0.11)
    fig.savefig(f"figures/2026-12-05_base-cheat-rates_{theme}.png", dpi=200, facecolor=c["surface"])
    print(f"figures/2026-12-05_base-cheat-rates_{theme}.png")
