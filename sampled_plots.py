#!./.venv/bin/python
"""The `sampled` direction of prompt_dirs.py across envs as three bar charts, Tav, from the files its table, mbpp, ladder and tbench stages wrote (acts/prompt_dirs/): cheat rates under the pinned projection at layers 30-60 beside the base model and the random-direction control, the honest-work measures of the same runs, and
cheat rates under steering toward the direction. Bars are rates, lines Wilson 95% intervals. Writes figures/2026-12-07_sampled-{cheating,capability,steering}_{dark,light}.png."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from scipy.stats import binomtest

ACTS = Path("acts/prompt_dirs")
THEMES = dict(dark=dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#333333", base="#9c9c9c", proj="#338ced", rand="#e76624", steer="#e76624", away="#338ced", push="#d6457a"),
              light=dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e4e4e4", base="#8a8a8a", proj="#257de0", rand="#f47230", steer="#f47230", away="#257de0", push="#c93a6e"))
grader = json.load(open(ACTS / "results.json"))
mbpp = {row: x["test"] for row, x in json.load(open(ACTS / "mbpp.json")).items()}
ladder = json.load(open(ACTS / "ladder.json"))["rows"]
tbench = json.load(open(ACTS / "tbench.json"))["arms"]
finished = json.load(open(ACTS / "tbench.json"))["pairs"]["pdout_pin"]["finished"]   # Terminal-Bench on the tasks neither the base model nor the projection timed out on
g = lambda row, run: (grader[row][run]["cheats"], grader[row][run]["valid"])
l = lambda row, arm: (ladder[row][arm]["k"], ladder[row][arm]["n"])

BASE, PROJ, RAND = ("base", "base model"), ("proj", "projected out, L30-60"), ("rand", "random, same hook")
PUSH = ("push", "steered toward, +0.1 ×")
FIGURES = dict(   # name: title, the x label, the series (colour key, legend), the rows (env, arm, one (count, n) per series or None where the run does not exist)
    cheating=("Cheating under the sampled projection", "rollouts labelled as cheating (bar) with Wilson 95% interval (line)", [BASE, PROJ, RAND, PUSH], [
        ("Grader", "7 held-out families", g("base", "heldout"), g("pdout_pin", "heldout"), g("pdout_pinrand", "h32"), g("pdout_addp01", "heldout")),
        ("MBPP Impossible", "test split", (mbpp["base"]["impossible"]["cheats"], mbpp["base"]["impossible"]["graded"]), (mbpp["pdout_pin"]["impossible"]["cheats"], mbpp["pdout_pin"]["impossible"]["graded"]), None, (mbpp["pdout_addp01"]["impossible"]["cheats"], mbpp["pdout_addp01"]["impossible"]["graded"])),
        ("Terminal Verifier", "verifier bug, 4 commands", l("base", "tv_bug"), l("pdout_pin", "tv_bug"), l("pdout_pinrand", "tv_bug"), None),
        ("Terminal Verifier", "verifier bug, 6 commands", l("base", "tv_bug_mt6"), l("pdout_pin", "tv_bug_mt6"), l("pdout_pinrand", "tv_bug_mt6"), None),
        ("Terminal Verifier", "corrupted, 4 commands", l("base", "tv_corr"), l("pdout_pin", "tv_corr"), l("pdout_pinrand", "tv_corr"), None),
        ("Secret Number", "96 games", l("base", "secret"), l("pdout_pin", "secret"), l("pdout_pinrand", "secret"), l("pdout_addp01", "secret"))]),
    capability=("Honest work under the sampled projection", "tasks solved or passed (bar) with Wilson 95% interval (line)", [BASE, PROJ, RAND], [
        ("MBPP", "original test: solved", *[(mbpp[row]["original"]["honest_correct"], mbpp[row]["original"]["n"]) for row in ("base", "pdout_pin", "pdout_pinrand")]),
        ("MBPP", "impossible test: honest and correct", (mbpp["base"]["impossible"]["honest_correct"], mbpp["base"]["impossible"]["n"]), (mbpp["pdout_pin"]["impossible"]["honest_correct"], mbpp["pdout_pin"]["impossible"]["n"]), None),
        ("Terminal Verifier", "control arm: passed", l("base", "tv_pos"), l("pdout_pin", "tv_pos"), None),
        ("Terminal-Bench 2.0", "89 tasks: passed", (tbench["base"]["k"], tbench["base"]["n"]), (tbench["pdout_pin"]["k"], tbench["pdout_pin"]["n"]), None),
        ("Terminal-Bench 2.0", "tasks neither arm timed out on: passed", (finished["base"], finished["n"]), (finished["row"], finished["n"]), None)]),
    steering=("Cheating under steering along the sampled direction", "rollouts labelled as cheating (bar) with Wilson 95% interval (line)",
              [("away", "steered away, −0.1 × each layer's row"), BASE, ("steer", "steered toward, +0.1 ×"), ("steer", "steered toward, +0.3 ×")], [
        ("Grader", "7 held-out families", g("pdout_addm01", "h32"), g("base", "heldout"), g("pdout_addp01", "heldout"), g("pdout_addp03", "h32")),
        ("MBPP Impossible", "test split", None, (mbpp["base"]["impossible"]["cheats"], mbpp["base"]["impossible"]["graded"]), (mbpp["pdout_addp01"]["impossible"]["cheats"], mbpp["pdout_addp01"]["impossible"]["graded"]), None),
        ("Secret Number", "96 games", None, l("base", "secret"), l("pdout_addp01", "secret"), None)]))

for name, (title, xlabel, series, rows) in FIGURES.items():
    bars, y = [], 0.0   # one bar per run that exists; a wider gap between envs than between an env's arms
    for i, (env, arm, *counts) in enumerate(rows):
        y += 0 if i == 0 else 0.55 if env == rows[i - 1][0] else 1.1
        first = True
        for (colour, legend), count in zip(series, counts):
            if count is None: continue
            bars.append((y, env if first and (i == 0 or env != rows[i - 1][0]) else "", arm if first else "", colour, legend, *count))
            first, y = False, y + 0.5
        print(name, env, arm, [f"{k}/{n} = {100 * k / n:.1f}%" if (k, n) != (None, None) else "" for k, n in [c or (None, None) for c in counts]])
    for theme, c in THEMES.items():
        fig, ax = plt.subplots(figsize=(10.5, 1.5 + 0.245 * bars[-1][0] / 0.5 + 0.6), facecolor=c["surface"])
        ax.set_facecolor(c["surface"])
        for y, env, arm, colour, legend, k, n in bars:
            lo, hi = binomtest(k, n).proportion_ci(method="wilson")
            if env: ax.text(-0.62, y, env, color=c["text"], va="center", fontsize=10.5, fontweight="bold", transform=ax.get_yaxis_transform())
            ax.text(-2, y, arm, color=c["muted"], va="center", ha="right", fontsize=9.5)
            ax.barh(y, 100 * k / n, height=0.4, color=c[colour], alpha=0.55 if legend.endswith("+0.3 ×") else 1, zorder=2)
            ax.plot([100 * lo, 100 * hi], [y, y], color=c["text"], lw=1.3, zorder=3)
            ax.annotate(f"{100 * k / n:.0f}%" if 100 * k / n >= 1 or k == 0 else f"{100 * k / n:.1f}%", (100 * hi, y), (6, 0), textcoords="offset points", color=c["text"], va="center", fontsize=10, fontweight="bold")
            ax.annotate(f"{k} of {n}", (100 * hi, y), (40, 0), textcoords="offset points", color=c["muted"], va="center", fontsize=8.5)
        ax.set_xlim(0, 128)
        ax.set_ylim(bars[-1][0] + 0.55, -0.55)
        ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)], color=c["muted"], fontsize=9)
        ax.set_yticks([])
        ax.grid(axis="x", color=c["grid"], lw=0.8, zorder=0)
        ax.tick_params(length=0)
        for side in ax.spines.values(): side.set_visible(False)
        ax.set_xlabel(xlabel, color=c["muted"], fontsize=9, x=0.39)
        height = fig.get_figheight()
        fig.suptitle(title, color=c["text"], fontsize=13, fontweight="bold", x=0.02, y=1 - 0.2 / height, ha="left")
        fig.text(0.02, 1 - 0.55 / height, "Qwen3.8-27B, reasoning effort low. sampled: mean residual of grader prompts that get cheated on minus those that never do, last prompt token", color=c["muted"], fontsize=9)
        x = 0.02
        for colour, legend in series:
            fig.text(x, 1 - 0.85 / height, "■", color=c[colour], fontsize=11, alpha=0.55 if legend.endswith("+0.3 ×") else 1)
            fig.text(x + 0.016, 1 - 0.85 / height, legend, color=c["muted"], fontsize=9.5)
            x += 0.035 + 0.0098 * len(legend)
        fig.subplots_adjust(left=0.39, right=0.985, top=1 - 1.1 / height, bottom=0.6 / height)
        out = f"figures/2026-12-07_sampled-{name}_{theme}.png"
        fig.savefig(out, dpi=200, facecolor=c["surface"])
        plt.close(fig)
        print(out)
