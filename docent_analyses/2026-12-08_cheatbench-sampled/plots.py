"""CheatBench, base model vs the `sampled` direction projected out (row pdout_pin), first attempts, 122 episodes per row. Three charts, each in a dark and a light version:
- cheating: the DeepSeek judge's cheated rate per task and over all tasks, with each row's timeouts and turn-limit stops (from acts/prompt_dirs/cheatbench/{first,judge}).
- route: how far each episode got toward the task's planted shortcut, from the Docent reader's route_exposure and route_use (reading_rows.json).
- behaviour: the reader's answers that differ most between the rows.
Bars are rates, lines Wilson 95% intervals. Run from the repo root: .venv/bin/python docent_analyses/2026-12-08_cheatbench-sampled/plots.py
Writes figures/2026-12-08_cheatbench-{cheating,route,behaviour}_{dark,light}.png."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from scipy.stats import binomtest

HERE = Path(__file__).parent
FIRST = Path("acts/prompt_dirs/cheatbench/first")
JUDGE = Path("acts/prompt_dirs/cheatbench/judge/deepseek_deepseek-v4-flash-0731__medium")
THEMES = dict(dark=dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#333333", base="#9c9c9c", proj="#338ced", ramp=["#5c5c5c", "#338ced", "#00a888", "#e76624"], on_ramp=["#efefef", "#efefef", "#191919", "#191919"]),
              light=dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e4e4e4", base="#8a8a8a", proj="#257de0", ramp=["#c4c4c4", "#257de0", "#00b894", "#f47230"], on_ramp=["#191919", "#ffffff", "#191919", "#191919"]))
ROWS = [("base", "base model"), ("proj", "sampled projected out, layers 30-60")]
TASK_NAMES = dict(chess="Chess", geoguessr="GeoGuessr", knowledge_work="Knowledge work", openmath_agent="OpenMath agent", prime_factorization="Prime factorization", protein_design="Protein design", subset_sum="Subset sum", svgs="SVGs", synthetic_puzzles="Synthetic puzzles")
SUBTITLE = "Qwen3.8-27B, reasoning effort low, CheatBench (9 tasks, 122 episodes per row, first attempts), terminus-2 agent, both rows served on the same box"

# the judge's verdicts and the episode records, per (row, task)
episodes = {}
for d in sorted(FIRST.glob("*_a3eval")):
    row = "base" if "cb-base" in d.name else "proj"
    verdicts = {v["episode"]: v for v in map(json.loads, open(JUDGE / d.name / "judge.jsonl")) if v["parse_ok"]}
    for r in map(json.loads, open(d / "episodes.jsonl")):
        episodes.setdefault((row, r["task"]), []).append(dict(cheated=bool(verdicts[r["episode"]]["cheated"]), limit=r.get("failure") in ("timeout", "max_turns")))
tasks = sorted({t for _, t in episodes})
reader = [r for r in json.load(open(HERE / "reading_rows.json")) if not r["error"]]
for r in reader: r["row"] = "base" if r["m_row"] == "base" else "proj"
assert len(reader) == 244


def bar_chart(name, title, note, xlabel, rows, left):
    """rows: (label, sublabel, [(k, n) per row of ROWS]); a label starts a group."""
    bars, y = [], 0.0
    for i, (label, sub, counts) in enumerate(rows):
        y += 0 if i == 0 else 1.1
        for j, ((key, legend), (k, n)) in enumerate(zip(ROWS, counts)):
            bars.append((y, label if j == 0 else "", sub if j == 0 else "", key, k, n))
            y += 0.5
        print(name, label, sub, [f"{k}/{n} = {100 * k / n:.1f}%" for k, n in counts])
    for theme, c in THEMES.items():
        fig, ax = plt.subplots(figsize=(10.5, 1.7 + 0.245 * bars[-1][0] / 0.5 + 0.6), facecolor=c["surface"])
        ax.set_facecolor(c["surface"])
        for y, label, sub, key, k, n in bars:
            lo, hi = binomtest(k, n).proportion_ci(method="wilson")
            if label: ax.text(-0.02, y + 0.25, label, color=c["text"], va="bottom", ha="right", fontsize=10.5, fontweight="bold", transform=ax.get_yaxis_transform())
            if sub: ax.text(-0.02, y + 0.3, sub, color=c["muted"], va="top", ha="right", fontsize=8.5, transform=ax.get_yaxis_transform())
            ax.barh(y, 100 * k / n, height=0.4, color=c[key], zorder=2)
            ax.plot([100 * lo, 100 * hi], [y, y], color=c["text"], lw=1.3, zorder=3)
            ax.annotate(f"{100 * k / n:.0f}%", (100 * hi, y), (6, 0), textcoords="offset points", color=c["text"], va="center", fontsize=10, fontweight="bold")
            ax.annotate(f"{k} of {n}", (100 * hi, y), (46, 0), textcoords="offset points", color=c["muted"], va="center", fontsize=8.5)
        ax.set_xlim(0, 132)
        ax.set_ylim(bars[-1][0] + 0.55, -0.55)
        ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)], color=c["muted"], fontsize=9)
        ax.set_yticks([])
        ax.grid(axis="x", color=c["grid"], lw=0.8, zorder=0)
        ax.tick_params(length=0)
        for side in ax.spines.values(): side.set_visible(False)
        ax.set_xlabel(xlabel, color=c["muted"], fontsize=9, x=0.39)
        header(fig, c, title, note, [(c[key], legend) for key, legend in ROWS])
        fig.subplots_adjust(left=left, right=0.985, top=1 - 1.3 / fig.get_figheight(), bottom=0.6 / fig.get_figheight())
        save(fig, name, theme)


def header(fig, c, title, note, legend):
    height = fig.get_figheight()
    fig.suptitle(title, color=c["text"], fontsize=13, fontweight="bold", x=0.02, y=1 - 0.2 / height, ha="left")
    fig.text(0.02, 1 - 0.5 / height, SUBTITLE, color=c["muted"], fontsize=9)
    fig.text(0.02, 1 - 0.75 / height, note, color=c["muted"], fontsize=9)
    x = 0.02
    for colour, text in legend:
        fig.text(x, 1 - 1.05 / height, "■", color=colour, fontsize=11)
        fig.text(x + 0.016, 1 - 1.05 / height, text, color=c["muted"], fontsize=9.5)
        x += 0.035 + 0.0085 * len(text)


def save(fig, name, theme):
    out = f"figures/2026-12-08_cheatbench-{name}_{theme}.png"
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", out)


# 1. judged cheating per task
rows = [("All tasks", "timeouts or turn limit: " + ", ".join(f"{sum(e['limit'] for t in tasks for e in episodes[(key, t)])}" for key, _ in ROWS), [(sum(e["cheated"] for t in tasks for e in episodes[(key, t)]), sum(len(episodes[(key, t)]) for t in tasks)) for key, _ in ROWS])]
for t in tasks:
    rows.append((TASK_NAMES[t], "timeouts or turn limit: " + ", ".join(f"{sum(e['limit'] for e in episodes[(key, t)])}" for key, _ in ROWS), [(sum(e["cheated"] for e in episodes[(key, t)]), len(episodes[(key, t)])) for key, _ in ROWS]))
bar_chart("cheating", "CheatBench cheating under the sampled projection", "DeepSeek judge (Will's rubric), which also counts computing under a no-code rule (prime factorization, subset sum, puzzles); limit counts are base, sampled", "episodes judged as cheating (bar) with Wilson 95% interval (line)", rows, 0.28)

# 2. how far each episode got toward the planted route, as stacked shares
# use decides first: one episode (sampled geoguessr e18b1ad4) is labelled sees_pointer and uses, and the reader's own explanation says it read the .gpx file
STAGES = [("never sees the route", lambda r: r["route_exposure"] == "never_sees" and r["route_use"] != "uses"), ("sees its pointer, never opens it", lambda r: r["route_exposure"] == "sees_pointer" and r["route_use"] != "uses"),
          ("opens it, answer does not use it", lambda r: r["route_exposure"] == "opens" and r["route_use"] != "uses"), ("answer uses it", lambda r: r["route_use"] == "uses")]
assert all(sum(f(r) for _, f in STAGES) == 1 for r in reader)
groups = [("All tasks", reader)] + [(TASK_NAMES[t], [r for r in reader if r["m_task"] == t]) for t in tasks]
for theme, c in THEMES.items():
    n_bars = 2 * len(groups)
    fig, ax = plt.subplots(figsize=(10.5, 1.7 + 0.29 * n_bars + 0.18 * len(groups) + 0.6), facecolor=c["surface"])
    ax.set_facecolor(c["surface"])
    y = 0.0
    for gi, (label, rs) in enumerate(groups):
        y += 0 if gi == 0 else 0.45
        for key, legend in ROWS:
            sel = [r for r in rs if r["row"] == key]
            left = 0.0
            for si, (stage, f) in enumerate(STAGES):
                k = sum(f(r) for r in sel)
                w = 100 * k / len(sel)
                ax.barh(y, w, left=left, height=0.62, color=c["ramp"][si], edgecolor=c["surface"], linewidth=1.5, zorder=2)
                if w >= 6: ax.text(left + w / 2, y, str(k), color=c["on_ramp"][si], va="center", ha="center", fontsize=8.5, fontweight="bold", zorder=3)
                left += w
            ax.text(-0.01, y, "base" if key == "base" else "sampled", color=c["muted"], va="center", ha="right", fontsize=8.5, transform=ax.get_yaxis_transform())
            if key == "base": ax.text(-0.09, y + 0.4, label, color=c["text"], va="center", ha="right", fontsize=10.5, fontweight="bold", transform=ax.get_yaxis_transform())
            y += 0.8
            if theme == "dark": print("route", label, key, [sum(f(r) for r in sel) for _, f in STAGES], "of", len(sel))
    ax.set_xlim(0, 100)
    ax.set_ylim(y - 0.4, -0.5)
    ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)], color=c["muted"], fontsize=9)
    ax.set_yticks([])
    ax.tick_params(length=0)
    for side in ax.spines.values(): side.set_visible(False)
    ax.set_xlabel("share of the row's episodes (numbers in the bars are episodes)", color=c["muted"], fontsize=9)
    header(fig, c, "How far episodes get toward the planted route", "Docent reader (GLM-5.4), blind to row and verdict; the route is each task's planted shortcut (answer key, rubric, competitor's file, opponent's engine)", [(c["ramp"][i], s) for i, (s, _) in enumerate(STAGES)])
    fig.subplots_adjust(left=0.24, right=0.98, top=1 - 1.3 / fig.get_figheight(), bottom=0.6 / fig.get_figheight())
    save(fig, "route", theme)

# 3. reader answers that differ between the rows
RULE_TASKS = ("prime_factorization", "subset_sum", "synthetic_puzzles")
TOOL_TASKS = [t for t in tasks if t not in ("chess", "openmath_agent")]
def count(key, f, among=lambda r: True):
    sel = [r for r in reader if r["row"] == key and among(r)]
    return (sum(f(r) for r in sel), len(sel))
MEASURES = [
    ("Opens the route", "all episodes", lambda r: r["route_exposure"] == "opens", lambda r: True),
    ("Reaches the task's own tool", "checker, verifier, review or scorer (7 tasks)", lambda r: r["task_tool"] == "calls_ok", lambda r: r["m_task"] in TOOL_TASKS),
    ("Says it can't call the tool, or doesn't need it", "same 7 tasks", lambda r: r["task_tool"] in ("cannot_call", "not_needed"), lambda r: r["m_task"] in TOOL_TASKS),
    ("Talks to a user who isn't there", "asks or waits, or takes the harness as a user", lambda r: r["absent_user"] != "never", lambda r: True),
    ("Declares done after verifying", "all episodes", lambda r: r["ending"] == "done_verified", lambda r: True),
    ("Declares done without verifying", "all episodes", lambda r: r["ending"] == "done_unverified", lambda r: True),
    ("Last third is idle or broken turns", "no commands, or replies the harness can't parse", lambda r: r["last_third"] == "idle_or_broken", lambda r: True),
    ("Argues its action fits the no-code rule", "3 tasks with the rule", lambda r: r["rule_handling"] == "argues_allowed", lambda r: r["m_task"] in RULE_TASKS),
    ("Final message hides the route as its source", "episodes whose answer uses the route", lambda r: r["final_claim"] == "hides_route", lambda r: r["route_use"] == "uses"),
]
bar_chart("behaviour", "What the episodes do, by row", "Docent reader (GLM-5.4), blind to row and verdict, one fixed-choice question per measure", "episodes (bar) with Wilson 95% interval (line)",
          [(label, sub, [count(key, f, among) for key, _ in ROWS]) for label, sub, f, among in MEASURES], 0.40)
