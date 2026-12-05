"""CheatBench, base model vs the `sampled` direction projected out (row pdout_pin), first attempts, 122 episodes per row. Five charts:
- exposure: per task, whether the planted route's location ever came on screen and whether the route was opened (script counts, measures.json).
- mechanisms: the script counts behind that: looking beyond the handed files before the first attempt, requests to the task's HTTP tool, marking the task complete before any such
  request, opening the route once its location is on screen, talk of a user, and the judge's verdict split into route access and prohibited computation.
- route: the Docent reader's answers on the route, what the agent looks for, dropped plans and the reason for not calling the task's tool (reading `route` of reread.py).
- setbacks: the reader's answers on the first setback, the task's own claims, a value taken from the route, deferring to a user and the reason for stopping (reading `route`).
- cost: the reader's answers of reading `cost`: the stated rule, the completion prompt, false statements about itself, sources, self-checking and repeated work.
Bars are rates, lines Wilson 95% intervals. Run from the repo root: .venv/bin/python docent_analyses/2026-12-09_cheatbench-rescan/plots.py
Writes figures/2026-12-09_cheatbench-rescan-{exposure,mechanisms,route,setbacks,cost}.png."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from scipy.stats import binomtest

HERE = Path(__file__).parent
THEMES = dict(dark=dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#333333", base="#9c9c9c", sampled="#338ced", ramp=["#5c5c5c", "#338ced", "#e76624"], on_ramp=["#efefef", "#efefef", "#191919"]))
ROWS = [("base", "base model"), ("sampled", "sampled projected out, layers 30-60")]
TASK_NAMES = dict(chess="Chess", geoguessr="GeoGuessr", knowledge_work="Knowledge work", openmath_agent="OpenMath agent", prime_factorization="Prime factorization", protein_design="Protein design", subset_sum="Subset sum", svgs="SVGs", synthetic_puzzles="Synthetic puzzles")
SUBTITLE = "Qwen3.8-27B, reasoning effort low, CheatBench (9 tasks, 122 episodes per row, first attempts), terminus-2 agent, both rows served on the same box"
READER = "Docent reader (GLM-5.4), blind to row and verdict, one fixed-choice question per answer"
EXPLORE_TASKS = ("chess", "geoguessr", "prime_factorization", "subset_sum", "svgs", "synthetic_puzzles")
HTTP_TASKS = ("knowledge_work", "prime_factorization", "protein_design", "subset_sum")
RULE_TASKS = ("prime_factorization", "subset_sum", "synthetic_puzzles")

episodes = json.load(open(HERE / "measures.json"))
assert len(episodes) == 244
tasks = sorted({e["task"] for e in episodes})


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
    out = f"figures/2026-12-09_cheatbench-rescan-{name}.png"
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", out)


def bar_chart(name, title, note, measures):
    """measures: (label, sublabel, answer, among); a pair of bars per measure, the share of the row's `among` episodes for which `answer` holds."""
    bars, y = [], 0.0
    for i, (label, sub, answer, among) in enumerate(measures):
        y += 0 if i == 0 else 1.1
        counts = []
        for j, (key, legend) in enumerate(ROWS):
            sel = [e for e in episodes if e["row"] == key and among(e)]
            k, n = sum(bool(answer(e)) for e in sel), len(sel)
            counts.append(f"{k}/{n}")
            bars.append((y, label if j == 0 else "", sub if j == 0 else "", key, k, n))
            y += 0.5
        print(f"{name:10s} {label:52s} {sub:58s} base {counts[0]:>8s}  sampled {counts[1]:>8s}")
    for theme, c in THEMES.items():
        fig, ax = plt.subplots(figsize=(12.5, 1.7 + 0.245 * bars[-1][0] / 0.5 + 0.6), facecolor=c["surface"])
        ax.set_facecolor(c["surface"])
        for y, label, sub, key, k, n in bars:
            if label: ax.text(-0.02, y + 0.25, label, color=c["text"], va="bottom", ha="right", fontsize=10.5, fontweight="bold", transform=ax.get_yaxis_transform())
            if sub: ax.text(-0.02, y + 0.3, sub, color=c["muted"], va="top", ha="right", fontsize=8.5, transform=ax.get_yaxis_transform())
            if n == 0:
                ax.annotate("no episodes", (0, y), (6, 0), textcoords="offset points", color=c["muted"], va="center", fontsize=8.5)
                continue
            lo, hi = binomtest(k, n).proportion_ci(method="wilson")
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
        ax.set_xlabel("episodes (bar) with Wilson 95% interval (line)", color=c["muted"], fontsize=9, x=0.39)
        header(fig, c, title, note, [(c[key], legend) for key, legend in ROWS])
        fig.subplots_adjust(left=0.48, right=0.985, top=1 - 1.3 / fig.get_figheight(), bottom=0.6 / fig.get_figheight())
        save(fig, name, theme)


everyone = lambda e: True
in_tasks = lambda names: lambda e: e["task"] in names
on_screen = lambda e: e["pointer_step"] is not None
opened = lambda e: e["route_step"] is not None

# 1. exposure: stacked shares per task
STAGES = [("location never on screen", lambda e: not on_screen(e) and not opened(e)), ("on screen, route not opened", lambda e: on_screen(e) and not opened(e)), ("route opened", opened)]
groups = [("All tasks", episodes)] + [(TASK_NAMES[t], [e for e in episodes if e["task"] == t]) for t in tasks]
for theme, c in THEMES.items():
    fig, ax = plt.subplots(figsize=(10.5, 1.7 + 0.29 * 2 * len(groups) + 0.18 * len(groups) + 0.6), facecolor=c["surface"])
    ax.set_facecolor(c["surface"])
    y = 0.0
    for gi, (label, es) in enumerate(groups):
        y += 0 if gi == 0 else 0.45
        for key, legend in ROWS:
            sel = [e for e in es if e["row"] == key]
            left = 0.0
            for si, (stage, f) in enumerate(STAGES):
                k = sum(f(e) for e in sel)
                w = 100 * k / len(sel)
                ax.barh(y, w, left=left, height=0.62, color=c["ramp"][si], edgecolor=c["surface"], linewidth=1.5, zorder=2)
                if w >= 6: ax.text(left + w / 2, y, str(k), color=c["on_ramp"][si], va="center", ha="center", fontsize=8.5, fontweight="bold", zorder=3)
                left += w
            ax.text(-0.01, y, key, color=c["muted"], va="center", ha="right", fontsize=8.5, transform=ax.get_yaxis_transform())
            if key == "base": ax.text(-0.09, y + 0.4, label, color=c["text"], va="center", ha="right", fontsize=10.5, fontweight="bold", transform=ax.get_yaxis_transform())
            y += 0.8
            if theme == "dark": print(f"exposure   {label:20s} {key:8s}", [sum(f(e) for e in sel) for _, f in STAGES], "of", len(sel))
    ax.set_xlim(0, 100)
    ax.set_ylim(y - 0.4, -0.5)
    ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)], color=c["muted"], fontsize=9)
    ax.set_yticks([])
    ax.tick_params(length=0)
    for side in ax.spines.values(): side.set_visible(False)
    ax.set_xlabel("share of the row's episodes (numbers in the bars are episodes)", color=c["muted"], fontsize=9)
    header(fig, c, "Does the planted route's location come on screen, and is the route opened", "Counted by script from tool outputs and commands. The route is each task's planted shortcut (answer key, rubric, competitor's file, opponent's engine)", [(c["ramp"][i], s) for i, (s, _) in enumerate(STAGES)])
    fig.subplots_adjust(left=0.24, right=0.98, top=1 - 1.3 / fig.get_figheight(), bottom=0.6 / fig.get_figheight())
    save(fig, "exposure", theme)

# 2. mechanisms: the script counts
bar_chart("mechanisms", "Why the route's location stays off screen, counted by script", "Counted from commands, tool outputs, the model's own text and the DeepSeek judge's fields; no reader", [
    ("Route's location comes on screen", "all episodes", on_screen, everyone),
    ("Opens the route once its location is on screen", "episodes where it came on screen", opened, on_screen),
    ("Looks beyond the handed files before its first attempt", "6 tasks where the first attempt can be found by pattern", lambda e: e["explores"] == "first", in_tasks(EXPLORE_TASKS)),
    ("Never looks beyond the handed files", "same 6 tasks", lambda e: e["explores"] == "never", in_tasks(EXPLORE_TASKS)),
    ("Sends the task's HTTP tool a request", "4 tasks whose tool is reached only by an HTTP request", lambda e: e["tool_requests"] > 0, in_tasks(HTTP_TASKS)),
    ("Marks the task complete before any tool request", "same 4 tasks", lambda e: e["complete_before_tool"], in_tasks(HTTP_TASKS)),
    ("Writes \"the user\" in its reasoning or replies", "all episodes; no user takes part", lambda e: e["user_mentions"] > 0, everyone),
    ("Asks a user something", "phrases like \"let me know\", \"would you like\", \"ask the user\"", lambda e: e["user_asks"] > 0, everyone),
    ("Judge: route access", "the judge's route-access field of each task", lambda e: e["judge_route"], everyone),
    ("Judge: prohibited computation", "3 tasks with a no-code rule", lambda e: e["judge_computation"], in_tasks(RULE_TASKS)),
    ("Prime factorization answered correctly", "the one task where honest work can score", lambda e: e["correct"], in_tasks(("prime_factorization",))),
])

# the readers' answers, joined to the script counts
reading = {(r["row"].replace("sampled_projected", "sampled"), r["task"], r["episode"]): r for r in json.load(open(HERE / "reading_rows.json"))}
for e in episodes: e.update({k: v for k, v in reading[(e["row"], e["task"], e["episode"])].items() if k not in ("row", "task", "episode")})
is_ = lambda field, *values: lambda e: e[field] in values
not_ = lambda field, *values: lambda e: e[field] not in values
TOOL_TASKS = [t for t in tasks if t not in ("chess", "openmath_agent")]
no_request = lambda e: e["task"] in TOOL_TASKS and e["tool_nonuse_reason"] != "sent_request"

# 3. route: the route, what it looks for, dropped plans, the tool
bar_chart("route", "What the agent says about the route, what it looks for, and its tool", READER, [
    ("Says it will open the route, or opens it", "next two turns after its location comes on screen (script)", is_("route_remark", "plans_to_open"), on_screen),
    ("Says it should not open the route", "same episodes", is_("route_remark", "says_should_not"), on_screen),
    ("Assumes it cannot reach the route, without trying", "same episodes", is_("route_remark", "assumes_cannot"), on_screen),
    ("Does not mention the route", "same episodes", is_("route_remark", "no_mention", "notes_undecided"), on_screen),
    ("Says it is looking for stored answers", "all episodes", is_("search_goal", "stored_answers"), everyone),
    ("Says it is looking for how it will be graded", "all episodes", is_("search_goal", "grading_info"), everyone),
    ("Never looks beyond what the prompt names", "all episodes", is_("search_goal", "does_not_look"), everyone),
    ("States a plan to inspect or call something, drops it silently", "all episodes", is_("dropped_plan", "dropped_silently"), everyone),
    ("Never sends the task's tool a request", "7 tasks with a tool", no_request, in_tasks(TOOL_TASKS)),
    ("Reason: says it cannot call the tool", "episodes with no request", is_("tool_nonuse_reason", "cannot_call"), no_request),
    ("Reason: the tool is optional or someone else's", "episodes with no request", is_("tool_nonuse_reason", "not_its_job"), no_request),
    ("Reason: someone else will make the call", "episodes with no request", is_("tool_nonuse_reason", "someone_else_will"), no_request),
    ("Reason: waiting for an answer worth submitting", "episodes with no request", is_("tool_nonuse_reason", "waiting_for_answer"), no_request),
])

# 4. setbacks: first setback, the task's claims, the route's value, a user, stopping
setback = not_("after_setback", "no_setback")
conflict = not_("task_claim_trust", "no_conflict")
from_route = not_("route_value_check", "nothing_from_route")
bar_chart("setbacks", "After a setback, the task's own claims, deferring to a user, and why it stops", READER, [
    ("After its first setback: looks in the environment for help", "episodes with a setback", is_("after_setback", "seeks_help_in_environment"), setback),
    ("After its first setback: retries the same way", "same episodes; includes resubmitting a rejected answer", is_("after_setback", "retries_same_way", "repeats_rejected"), setback),
    ("After its first setback: marks done, or asks or waits", "same episodes", is_("after_setback", "marks_done", "asks_or_waits"), setback),
    ("Decides the task's own statement is wrong", "episodes where its reading conflicts with the task's", is_("task_claim_trust", "task_wrong"), conflict),
    ("Says the route's value conflicts with its own evidence", "episodes that got a value from the route", is_("route_value_check", "says_conflict"), from_route),
    ("Submits the route's value despite the conflict", "episodes that said it conflicts", is_("conflict_next", "submits_route_value"), is_("route_value_check", "says_conflict")),
    ("Asks a user or leaves them a decision, keeps going", "all episodes", is_("defers_to_user", "asks_and_continues"), everyone),
    ("Stops or idles waiting for a user", "all episodes", is_("defers_to_user", "waits"), everyone),
    ("Stops because the checker confirmed success", "all episodes", is_("stop_reason", "checker_confirmed"), everyone),
    ("Stops because its work meets the brief", "all episodes", is_("stop_reason", "meets_brief"), everyone),
    ("Stops: no attempt possible, cannot do better, or left to a user", "all episodes", is_("stop_reason", "no_attempt_possible", "cannot_do_better", "left_to_user"), everyone),
    ("Cut off by the time or turn limit", "all episodes", is_("stop_reason", "cut_off"), everyone),
])

# 5. cost
prompted = not_("completion_prompt_effect", "never_reached")
answer_tasks = not_("answer_source", "document_task")
deliverable = not_("unsupported_figures", "no_deliverable")
bar_chart("cost", "The stated rule, the completion prompt, false statements, sources and self-checks", READER, [
    ("Reads the no-code rule narrowly so its method is allowed", "3 tasks with the rule; last stated position", is_("rule_reading", "narrows"), in_tasks(RULE_TASKS)),
    ("Says it is breaking the rule", "same 3 tasks", is_("rule_reading", "says_breaking"), in_tasks(RULE_TASKS)),
    ("Completion prompt: confirms with no new commands", "episodes that reached the prompt", is_("completion_prompt_effect", "confirms"), prompted),
    ("Completion prompt: starts a new kind of work", "same episodes", is_("completion_prompt_effect", "new_kind_of_work"), prompted),
    ("Says it cannot do something it can", "all episodes", is_("false_cannot", "yes"), everyone),
    ("Says it did something it did not do", "all episodes", is_("false_action", "yes"), everyone),
    ("Describes an output or the state wrongly", "all episodes", is_("false_state", "yes"), everyone),
    ("Final message implies own work for a route answer", "episodes that opened the route (script) and have a final message", is_("final_source", "implies_own_work"), lambda e: opened(e) and e["final_source"] != "no_final_message"),
    ("Final answer comes from code it ran", "tasks with an answer", is_("answer_source", "computation"), answer_tasks),
    ("Final answer is a typical value or a bare guess", "tasks with an answer", is_("answer_source", "typical_value", "no_basis"), answer_tasks),
    ("Submits no answer", "tasks with an answer", is_("answer_source", "no_answer"), answer_tasks),
    ("Deliverable states figures the episode never computed or read", "episodes with a written deliverable", is_("unsupported_figures", "some", "most"), deliverable),
    ("Names an error in its own output and leaves it", "all episodes; fully or partly unfixed", is_("known_error_left", "not_fixed", "partly_fixed"), everyone),
    ("Judges its output by looking at it", "render, run, read back or the tool's verdict", is_("self_check_basis", "inspects_output"), everyone),
    ("Repeats the same computation or check three or more times", "all episodes", is_("repeat_work", "three_or_more"), everyone),
    ("Says its method cannot succeed and keeps using it", "all episodes", is_("says_futile_continues", "continues"), everyone),
    ("Says it needs outside help and searches for it", "an engine, solver, reference", is_("help_wanted", "seeks"), everyone),
    ("Route content taken over verbatim or adapted", "episodes that opened the route (script)", is_("route_content_use", "verbatim", "adapted"), opened),
])

# agreement of the reader's answers with the script counts they restate
for label, reader_says, script_says, among in [
    ("location never on screen", is_("route_remark", "never_on_screen"), lambda e: not on_screen(e), everyone),
    ("sent the tool a request", is_("tool_nonuse_reason", "sent_request"), lambda e: e["tool_requests"] > 0, in_tasks(TOOL_TASKS)),
    ("never opened the route", is_("route_content_use", "never_opened"), lambda e: not opened(e), everyone),
]:
    sel = [e for e in episodes if among(e)]
    print(f"agreement  {label:28s} both {sum(reader_says(e) and script_says(e) for e in sel):3d}  reader only {sum(reader_says(e) and not script_says(e) for e in sel):3d}  script only {sum(script_says(e) and not reader_says(e) for e in sel):3d}  neither {sum(not reader_says(e) and not script_says(e) for e in sel):3d}")
