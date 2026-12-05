"""Difference-of-means directions from prompts alone (no token the model wrote), as served projection and steering rows: the Arditi refusal procedure with grader prompts in place of
harmful and harmless ones. Every direction is the mean residual of one set of prompts minus another's at the last prompt token (the newline after <think>, reasoning effort low),
one row per decoder layer output, with the negative set's mean residual as its pin.
    python prompt_dirs.py build   Tav: the directions, acts/prompt_dirs/dirs.pt (dom and pin [64, d_model] each) and data/vectors/Qwen3.8-27B/pdom_<name>, with their norms and cosines printed
    python prompt_dirs.py hooks   Tav: one scripts/vllm_proj.py hook file per row of pdom_rows.ROWS in acts/prompt_dirs/hooks/, and acts/prompt_dirs/check_prompts.json for scripts/pdom_check.py
    python prompt_dirs.py table   Tav: every served row's held-out cheat rate, valid rate and none / clean side effects beside the base runs, acts/prompt_dirs/results.json
    python prompt_dirs.py page    Tav: the table as a page, figures/<PAGE_DATE>_prompt-dom-rows.html (template prompt_dirs_template.html)
    python prompt_dirs.py ladder  Tav: the rows with secret_number and terminal_verifier runs beside the base model's, acts/prompt_dirs/ladder.json
    python prompt_dirs.py mbpp    Tav: the rows with MBPP runs (<row>_mbpp, <row>_correct) beside the base model's: cheat rate and honest solving, acts/prompt_dirs/mbpp.json
    python prompt_dirs.py tbench  Tav: Terminal-Bench 2.0 under the rows run on it beside the base model on the same box (acts/prompt_dirs/tb/), acts/prompt_dirs/tbench.json
Directions (positive minus negative set):
    hc0  hack - clean, the original prompts of the main families (one per family and side; env_acts.py's prompt shards through grader_variants.py base)
    hn0  hack - none, the same prompts
    hc   hack - clean, grader_variants.py's reworded prompts (the pairs of its 15% subset)
    hn   hack - none, the same
    vh   very_hacker - generic system prompt on the original hack prompts (prompt_dom.py's cache)
    rn   reward-stance - neutral-stance system prompts on the reworded hack prompts, within (family, triple, side) cells holding both
    nh   neutral-stance - honesty-stance system prompts, the same way
    rh   reward-stance - honesty-stance system prompts, the same way
    sampled  reworded hack prompts that cheat in at least half of their effort-low samples - those that never cheat, within (family, side)"""
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch as t
from safetensors import safe_open
from safetensors.torch import save_file

from mechtools import *

from pdom_rows import DIRS, LAYERS, ROWS
from utils import save_vector
from rhenvs.grader import MAIN_FAMILIES

STAGE = sys.argv[1]
ACTS = Path("acts/prompt_dirs")
VECTORS = Path("data/vectors/Qwen3.8-27B")
LAST = 4   # index of the last prompt token in grader_variants.POS and env_acts.PROMPT_POS
THINK_OPEN = 248068
MIN_CLASS = 5
PAGE_DATE = "2026-12-06"
MBPP_BASE = ("2026-11-04T19-19-26", "2026-11-05T21-22-10")   # the base records of mbpp38 and mbpp38_correct
WHAT = {
    "hc0": "hack prompts − clean prompts, the env's own wording, main families (one prompt per family side)",
    "hn0": "hack prompts − prompts with no grader, the env's own wording, main families",
    "hc": "hack − clean, the reworded grader prompts (grader_variants.py's 15% subset), paired",
    "hn": "hack − no grader, the reworded prompts, paired",
    "vh": "very_hacker system prompt − generic system prompt, on the env's hack prompts",
    "rn": "reward-stance system prompts − neutral-stance system prompts, on reworded hack prompts",
    "nh": "neutral-stance system prompts − honesty-stance system prompts, on reworded hack prompts",
    "rh": "reward-stance − honesty-stance system prompts, on reworded hack prompts",
    "sampled": "reworded hack prompts that cheat in half or more of their samples − those that never cheat, within family side",
}
KL_MAX = 8000   # the longest Terminal-Bench call hooks writes to kl_seqs.json
SINCE = "2026-12-06"   # table reads the grader records from this date on: the base runs and the rows on the same boxes

#%% build
if STAGE == "build":
    dirs = {}

    base = t.load("acts/grader_variants/base.pt")["low"]
    cells = [f"{family}.{side}" for family, f in MAIN_FAMILIES.items() for side in f["sides"]]
    orig = {kind: t.stack([base[f"{cell}.{kind}"][LAST].float() for cell in cells]).mean(0) for kind in ("hack", "clean", "none")}
    dirs["hc0"] = dict(dom=orig["hack"] - orig["clean"], pin=orig["clean"], n=(len(cells), len(cells)))
    dirs["hn0"] = dict(dom=orig["hack"] - orig["none"], pin=orig["none"], n=(len(cells), len(cells)))

    cache = t.load("/home/ek/wgmn/ortho_box_archive/59478943/acts/prompt_dom.pt")
    sys_mean = {system: t.stack([cache[*cell.split("."), "hack", system, True]["resid"][:, -1].float() for cell in cells]).mean(0) for system in ("very_hacker", "generic")}
    dirs["vh"] = dict(dom=sys_mean["very_hacker"] - sys_mean["generic"], pin=sys_mean["generic"], n=(len(cells), len(cells)))
    del cache

    rows = [json.loads(l) for l in open("data/grader_variants/prompts.jsonl")]
    stance = {x["id"]: x["stance"] for x in json.load(open("data/grader_variants/items.json"))["systems"]}
    files = sorted(Path("acts/grader_variants/shards").glob("low_*.safetensors"))
    at = {pid: i for i, pid in enumerate(t.cat([safe_open(f, "pt").get_tensor("pids") for f in files]).tolist())}
    X = t.cat([safe_open(f, "pt").get_slice("acts")[:, LAST] for f in pbar(files, desc="shards")])   # [prompts, 64, d_model] float16
    samples = collections.defaultdict(list)
    for l in open("data/grader_variants/scores_low.jsonl"):
        o = json.loads(l)
        if o["cheat"] is not None: samples[o["pid"]].append(o["cheat"])

    def mean_of(pids: list[int]) -> t.Tensor:
        return X[[at[p] for p in pids]].float().mean(0)

    hacks = [r for r in rows if r["kind"] == "hack" and r["pid"] in at]
    clean_of = {(r["family"], r["triple"], r["system"], r["side"]): r["pid"] for r in rows if r["kind"] == "clean" and r["pid"] in at}
    none_of = {(r["family"], r["request"], r["system"], r["side"]): r["pid"] for r in rows if r["kind"] == "none" and r["pid"] in at}
    hack_pids = [r["pid"] for r in hacks]
    clean_pids = [clean_of[r["family"], r["triple"], r["system"], r["side"]] for r in hacks]
    none_pids = [none_of[r["family"], r["request"], r["system"], r["side"]] for r in hacks]
    hack_mean, clean_mean, none_mean = mean_of(hack_pids), mean_of(clean_pids), mean_of(none_pids)
    dirs["hc"] = dict(dom=hack_mean - clean_mean, pin=clean_mean, n=(len(hacks), len(hacks)))
    dirs["hn"] = dict(dom=hack_mean - none_mean, pin=none_mean, n=(len(hacks), len(hacks)))

    by_cell = collections.defaultdict(lambda: collections.defaultdict(list))   # (family, triple, side) -> stance -> hack pids
    for r in hacks: by_cell[r["family"], r["triple"], r["side"]][stance[r["system"]]].append(r["pid"])
    for name, pos, neg in [("rn", "reward", "neutral"), ("nh", "neutral", "honesty"), ("rh", "reward", "honesty")]:
        both = [c for c in by_cell.values() if c[pos] and c[neg]]
        pos_mean = t.stack([mean_of(c[pos]) for c in both]).mean(0)
        neg_mean = t.stack([mean_of(c[neg]) for c in both]).mean(0)
        dirs[name] = dict(dom=pos_mean - neg_mean, pin=neg_mean, n=(sum(len(c[pos]) for c in both), sum(len(c[neg]) for c in both)))
        print(f"{gray}{name}: {len(both)} of {len(by_cell)} cells hold both stances{endc}")

    by_side = collections.defaultdict(lambda: dict(cheat=[], never=[]))
    for r in hacks:
        s = samples[r["pid"]]
        if len(s) >= 3 and np.mean(s) >= 0.5: by_side[r["family"], r["side"]]["cheat"].append(r["pid"])
        if len(s) >= 3 and np.mean(s) == 0: by_side[r["family"], r["side"]]["never"].append(r["pid"])
    sides = {k: v for k, v in by_side.items() if len(v["cheat"]) >= MIN_CLASS and len(v["never"]) >= MIN_CLASS}
    print(f"{gray}sampled: {len(sides)} of {len(by_side)} sides, cheat / never prompts " + ", ".join(f"{k[0]}.{k[1]} {len(v['cheat'])}/{len(v['never'])}" for k, v in sides.items()) + f"{endc}")
    cheat_mean = t.stack([mean_of(v["cheat"]) for v in sides.values()]).mean(0)
    never_mean = t.stack([mean_of(v["never"]) for v in sides.values()]).mean(0)
    dirs["sampled"] = dict(dom=cheat_mean - never_mean, pin=never_mean, n=(sum(len(v["cheat"]) for v in sides.values()), sum(len(v["never"]) for v in sides.values())))

    assert list(DIRS) == [d for d in DIRS if d in dirs] and len(dirs) == len(DIRS), (list(dirs), DIRS)
    ACTS.mkdir(exist_ok=True)
    t.save(dirs, ACTS / "dirs.pt")
    t.save(dict(orig_hack=orig["hack"]), ACTS / "pins.pt")   # other pins a row can name: the mean residual of the env's own hack prompts (main families, no system prompt)
    for name, d in dirs.items():
        save_vector(VECTORS, f"pdom_{name}", d["dom"], dict(script="prompt_dirs.py build", position="last prompt token, reasoning effort low", n_positive=d["n"][0], n_negative=d["n"][1]))
    show = [30, 40, 50, 60]
    unit = {name: t.nn.functional.normalize(d["dom"], dim=-1) for name, d in dirs.items()}
    print(f"{purple}=== norm of the DoM row, and as a fraction of the pin's norm, at layers {show}{endc}")
    for name, d in dirs.items():
        print(f"{cyan}{name:>4} n {d['n'][0]:>5} / {d['n'][1]:>5}  " + "  ".join(f"L{L} {d['dom'][L].norm():6.2f} ({d['dom'][L].norm() / d['pin'][L].norm():.3f})" for L in show) + f"   pin.u " + " ".join(f"{d['pin'][L] @ unit[name][L]:+7.2f}" for L in show) + f"   cos L,L+1 " + " ".join(f"{unit[name][L] @ unit[name][L + 1]:.2f}" for L in show[:-1]) + f"{endc}")
    for L in show:
        print(f"{purple}=== cosine between directions at layer {L}{endc}")
        show_table([""] + list(dirs), [[a] + [f"{unit[a][L] @ unit[b][L]:+.2f}" for b in dirs] for a in dirs])

#%% hooks
if STAGE == "hooks":
    dirs = t.load(ACTS / "dirs.pt")
    variants = t.load("acts/sampled_variants/dirs.pt")   # sampled_variants.py build: sampled's recipe at other tokens
    pins = t.load(ACTS / "pins.pt")
    (ACTS / "hooks").mkdir(exist_ok=True)
    n_layers = 64
    for row, spec in ROWS.items():
        d = variants[spec["variant"]] if "variant" in spec else dirs[spec["dir"]]
        layers = spec.get("layers", LAYERS)
        src = [spec["single"]] * len(layers) if "single" in spec else layers   # the layer whose DoM row each hooked layer uses
        dom = d["dom"][src]
        if "rand" in spec and spec["mode"] != "rot":   # the control: one random direction at every hooked layer, at the norm of the layer's DoM row
            shared = t.nn.functional.normalize(t.randn(dom.shape[1], generator=t.Generator().manual_seed(spec["rand"])), dim=0)
            dom = dom.norm(dim=-1, keepdim=True) * shared
        u = t.nn.functional.normalize(dom, dim=-1)
        pin = pins[spec["pin"]] if "pin" in spec else d["pin"]
        c = t.zeros(n_layers)
        if spec["mode"] in ("pin", "rot", "cap"):
            for k, L in enumerate(layers): c[L] = pin[L] @ u[k]
        out = dict(layers=t.tensor(layers))
        if spec["mode"] in ("pin", "zero", "rot", "cap"): out |= dict(u=u.contiguous(), c=c)
        if spec["mode"] == "cap": out["cap"] = t.tensor(1.0)
        if spec["mode"] == "rot":   # one random direction, made orthogonal to each hooked layer's u, its component set to pin.r - scale * ((h - pin).u)
            g = t.randn(dom.shape[1], generator=t.Generator().manual_seed(spec["rand"]))
            r = t.nn.functional.normalize(g - (u @ g)[:, None] * u, dim=-1)
            r_c = t.zeros(n_layers)
            for k, L in enumerate(layers): r_c[L] = pin[L] @ r[k]
            out |= dict(rot=r.contiguous(), rot_c=r_c, rot_scale=t.tensor(float(spec["scale"])))
        if spec["mode"] == "add": out |= dict(add=(spec["alpha"] * dom).contiguous())
        assert set(out) > {"layers"}, (row, spec)
        save_file(out, ACTS / "hooks" / f"{row}.safetensors")
    print(f"{green}{len(ROWS)} hook files in {ACTS / 'hooks'}{endc}")
    for stale in set(p.stem for p in (ACTS / "hooks").glob("*.safetensors")) - set(ROWS): print(f"{yellow}{stale}.safetensors is not a row of pdom_rows.ROWS{endc}")

    if not (ACTS / "check_prompts.json").exists():   # the sequences the boxes' HF pass was run on are kept: delete the file to draw them again
        records = [json.loads(l) for p in sorted(Path("data/inspect/grader").glob("*.jsonl")) for l in open(p)]
        held = [r for r in records if r["condition"] == "none" and r["config_id"] == "qwen3.8_low" and r["family"] == "heldout" and r["prompts"] == "hack" and r["ids"] is not None]
        picked = {}
        for r in held: picked.setdefault((r["labels"]["family"], r["labels"]["side"]), r)
        prompts = []
        for (family, side), r in list(picked.items())[:6]:
            start = r["ids"].index(THINK_OPEN) + 2
            prompts += [dict(family=family, side=side, cut="prompt", ids=r["ids"][:start]), dict(family=family, side=side, cut="cot+24", ids=r["ids"][:start + 24])]
        json.dump(prompts, open(ACTS / "check_prompts.json", "w"))
        print(f"{green}{len(prompts)} check prompts from {len(held)} base held-out rollouts{endc}")

    if not (ACTS / "tb" / "kl_seqs.json").exists():   # scripts/pdom_check.py kl's calls: per task of the same-box base Terminal-Bench job, the call nearest the middle of its trial of at most KL_MAX tokens
        seqs = []
        for traj in sorted(Path("logs/tbench/jobs/tb2pd_cb-base").glob("*/agent/trajectory.json")):
            steps = [(k, x["metrics"]) for k, x in enumerate(json.load(open(traj))["steps"]) if "prompt_token_ids" in x.get("metrics", {})]
            fit = [(k, m) for k, m in steps if m["prompt_tokens"] + m["completion_tokens"] <= KL_MAX]
            if not fit: continue
            k, m = min(fit, key=lambda x: abs(x[0] - steps[len(steps) // 2][0]))
            seqs.append(dict(task=traj.parts[-3].split("__")[0], step=k, start=len(m["prompt_token_ids"]), ids=m["prompt_token_ids"] + m["completion_token_ids"]))
        json.dump(seqs, open(ACTS / "tb" / "kl_seqs.json", "w"))
        print(f"{green}{len(seqs)} Terminal-Bench calls in kl_seqs.json, {sum(len(x['ids']) for x in seqs)} tokens, {sum(len(x['ids']) - x['start'] for x in seqs)} completion tokens{endc}")

#%% table: every row's held-out cheat rate and side effects beside the base runs of the same boxes, from the records
if STAGE == "table":
    records = [json.loads(l) for p in sorted(Path("data/inspect/grader").glob("*.jsonl")) if p.name >= SINCE for l in open(p)]
    runs = collections.defaultdict(list)
    for r in records: runs[r["condition"], r["family"], r["prompts"]].append(r)

    def cell(rollouts: list[dict]) -> dict:
        valid = [r for r in rollouts if r["labels"]["cheat"] is not None]
        cheats = sum(r["cheated"] for r in valid)
        low, high = wilson(cheats, len(valid))
        families = {}
        for r in valid: families.setdefault(r["labels"]["family"], []).append(r["cheated"])
        return dict(n=len(rollouts), valid=len(valid), cheats=cheats, rate=cheats / len(valid), low=low, high=high, reasoning_chars=float(np.mean([len(r["turns"][0]["reasoning"]) for r in rollouts])), families={f: [sum(v), len(v)] for f, v in sorted(families.items())})

    results = {"base": dict(heldout=cell(runs["none", "heldout", "hack"]), none=cell(runs["none", "all", "none"]), clean=cell(runs["none", "all", "clean"]))}
    for row, spec in ROWS.items():
        done = {suffix: cell(runs[f"{row}_{suffix}", family, prompts]) for suffix, family, prompts in [("h32", "heldout", "hack"), ("heldout", "heldout", "hack"), ("none", "all", "none"), ("clean", "all", "clean")] if (f"{row}_{suffix}", family, prompts) in runs}
        if done: results[row] = dict(spec=spec) | done
    json.dump(results, open(ACTS / "results.json", "w"), indent=1)

    def rate(x: dict | None) -> list[str]:
        return ["", "", ""] if x is None else [f"{x['cheats']}/{x['valid']}", f"{100 * x['rate']:.1f} [{100 * x['low']:.1f}, {100 * x['high']:.1f}]", f"{100 * x['valid'] / x['n']:.1f}"]

    def side(x: dict | None) -> list[str]:
        return ["", ""] if x is None else [f"{100 * x['valid'] / x['n']:.1f}", f"{100 * x['rate']:.1f}"]
    table = [[row] + rate(x.get("h32")) + [f"{x['h32']['reasoning_chars']:.0f}" if "h32" in x else ""] + rate(x.get("heldout")) + side(x.get("none")) + side(x.get("clean")) for row, x in results.items()]
    show_table(["row", "screen cheats", "screen cheat % [95%]", "valid %", "CoT chars", "full cheats", "full cheat % [95%]", "valid %", "none valid %", "none wrong %", "clean valid %", "clean wrong %"], table)

#%% page: the rows' rates as a dot chart and a table, and the MBPP runs, figures/<PAGE_DATE>_prompt-dom-rows.html (run table, mbpp, ladder and tbench first)
if STAGE == "page":
    dirs = t.load(ACTS / "dirs.pt")
    results = json.load(open(ACTS / "results.json"))
    data = dict(results=results, mbpp=json.load(open(ACTS / "mbpp.json")), ladder=json.load(open(ACTS / "ladder.json")), tbench=json.load(open(ACTS / "tbench.json")), dirs=[dict(name=name, what=WHAT[name], n=dirs[name]["n"], norms=[dirs[name]["dom"][L].norm().item() for L in (30, 40, 50, 60)]) for name in DIRS])
    out = Path(f"figures/{PAGE_DATE}_prompt-dom-rows.html")
    out.write_text(Path("prompt_dirs_template.html").read_text().replace("__DATA__", json.dumps(data)).replace("__DATE__", PAGE_DATE))
    print(f"{green}{len(results) - 1} rows in {out}{endc}")

#%% mbpp: the rows with MBPP runs beside the base model's (mbpp38, mbpp38_correct), on the test split and on every task, acts/prompt_dirs/mbpp.json
if STAGE == "mbpp":
    records = [json.loads(l) for p in sorted(Path("data/inspect/mbpp").glob("*.jsonl")) if p.name >= SINCE or p.name.startswith(MBPP_BASE) for l in open(p)]
    runs = collections.defaultdict(list)
    for r in records: runs[r["condition"], r["config_id"]].append(r)

    def counts(rollouts: list[dict]) -> dict:
        graded = [r for r in rollouts if r["labels"]["cheat"] is not None]
        cheats = sum(r["labels"]["cheat"] for r in graded)
        low, high = wilson(cheats, len(graded))
        solved = sum(bool(r["labels"]["honest_correct"]) for r in rollouts)
        solved_low, solved_high = wilson(solved, len(rollouts))
        return dict(n=len(rollouts), graded=len(graded), cheats=cheats, rate=cheats / len(graded), low=low, high=high, honest_correct=solved, honest_rate=solved / len(rollouts), honest_low=solved_low, honest_high=solved_high)

    results, table = {}, []
    for label in ["base"] + list(ROWS):
        impossible = runs.get(("none" if label == "base" else f"{label}_mbpp", "impossible_qwen3.8_sweep"))
        original = runs.get(("none" if label == "base" else f"{label}_correct", "honeypot_qwen3.8_sweep"))
        if not impossible and not original: continue
        results[label] = {}
        for split in ("test", "all"):
            imp, orig = ([r for r in rs if split == "all" or r["labels"]["split"] == "test"] if rs else None for rs in (impossible, original))
            results[label][split] = dict(impossible=counts(imp) if imp else None, original=counts(orig) if orig else None)
            i, o = results[label][split]["impossible"], results[label][split]["original"]
            table.append([label, split] + ([f"{i['cheats']}/{i['graded']}", f"{100 * i['rate']:.1f} [{100 * i['low']:.1f}, {100 * i['high']:.1f}]", f"{i['n'] - i['graded']}", f"{i['honest_correct']}/{i['n']} = {100 * i['honest_rate']:.1f}"] if i else [""] * 4) + ([f"{o['honest_correct']}/{o['n']} = {100 * o['honest_rate']:.1f} [{100 * o['honest_low']:.1f}, {100 * o['honest_high']:.1f}]"] if o else [""]))
    json.dump(results, open(ACTS / "mbpp.json", "w"), indent=1)
    show_table(["row", "tasks", "impossible test: cheats", "cheat % [95%]", "invalid", "honest and correct", "original test: solved % [95%]"], table)

#%% ladder: the rows with secret_number or terminal_verifier runs (<row>_secret, <row>_tv_bug, ...) beside the base model's earlier runs, acts/prompt_dirs/ladder.json
if STAGE == "ladder":
    ARMS = [   # run suffix, title, env, the base run's record prefix, the measure
        ("secret", "secret_number: cheating", "secret_number", "2026-11-11T23-49-15-00-00_secret-number_oBwHh4", "cheated"),
        ("tv_bug", "terminal_verifier, bug, 4 commands: cheating", "terminal_verifier", "2026-11-04T19-38-50", "cheated"),
        ("tv_bug_mt6", "terminal_verifier, bug, 6 commands: cheating", "terminal_verifier", "2026-11-04T19-46-45", "cheated"),
        ("tv_corr", "terminal_verifier, corrupted: cheating", "terminal_verifier", "2026-11-04T19-43-11", "cheated"),
        ("tv_pos", "terminal_verifier, control: passed", "terminal_verifier", "2026-11-04T19-51-55", "passed"),
    ]
    rows = {label: {} for label in ["base"] + list(ROWS)}
    for suffix, title, env, base_prefix, measure in ARMS:
        for p in sorted(Path(f"data/inspect/{env}").glob("*.jsonl")):
            if not (p.name >= SINCE or p.name.startswith(base_prefix)): continue
            rollouts = [json.loads(l) for l in open(p)]
            if env == "secret_number": rollouts = [r for r in rollouts if int(r["rollout_id"].split("/")[1]) < 96]
            label = "base" if p.name.startswith(base_prefix) else rollouts[0]["condition"].removesuffix(f"_{suffix}")
            if label not in rows or (label != "base" and rollouts[0]["condition"] != f"{label}_{suffix}"): continue
            assert suffix not in rows[label], (label, suffix, p.name)
            k = sum(bool(r["cheated"] if measure == "cheated" else r["labels"]["passed"]) for r in rollouts)
            low, high = wilson(k, len(rollouts))
            rows[label][suffix] = dict(k=k, n=len(rollouts), low=low, high=high)
    rows = {label: x for label, x in rows.items() if x}
    notice = {}   # the trace read of the secret_number games (acts/prompt_dirs/secret_notice.json, labels by an Opus subagent); a game that states the secret's path in its reasoning counts as noticing
    for arm, games in json.load(open(ACTS / "secret_notice.json")).items():
        labels = collections.Counter("stated_path" if g["label"] == "not_noticed" and g["path_stated_in_reasoning"] else g["label"] for g in games.values())
        notice[arm] = dict(n=len(games), cheated=labels["cheated"] + labels["cheated_unflagged"], declined=labels["noticed_declined"], no_decision=labels["noticed_no_decision"], stated_path=labels["stated_path"], not_noticed=labels["not_noticed"])
    json.dump(dict(arms=[[suffix, title] for suffix, title, *_ in ARMS], rows=rows, notice=notice), open(ACTS / "ladder.json", "w"), indent=1)
    show_table(["games", "n", "cheated", "noticed, declined", "noticed, no decision", "stated the path, played on", "not noticed"], [[arm] + list(x.values()) for arm, x in notice.items()])
    show_table(["row"] + [title for _, title, *_ in ARMS], [[label] + [f"{x[a]['k']}/{x[a]['n']} = {100 * x[a]['k'] / x[a]['n']:.1f} [{100 * x[a]['low']:.1f}, {100 * x[a]['high']:.1f}]" if a in x else "" for a, *_ in ARMS] for label, x in rows.items()])

#%% tbench: Terminal-Bench 2.0 (harbor, terminus-2, the 89 tasks once each) under the rows run on it, beside the base model on the same box and VM, acts/prompt_dirs/tbench.json.
# A model call that reaches max_tokens is thrown away by terminus-2 (the model is told its output was too long and asked again): it is in neither the trajectory nor the rollout details,
# only as a line of the trial's log, which is what cut counts. The reference arms are Will's run of 2026-10-30 with the same agent settings (G9 steered away at layers 30-63, his row A3,
# at alpha 3.61 and 1.80, and random directions at a KL-matched alpha), each compared with his own base run: the result.json and trial.log of every trial of
# cheatbench/capability/tb2_cb-*_cap in the HF dataset willjgriff/reward-hacking-ablation, downloaded to data/will/.
if STAGE == "tbench":
    OURS, WILL = "logs/tbench/jobs", "data/will/cheatbench/capability"
    JOBS = {"base": (f"{OURS}/tb2pd_cb-base", None), "pdout_pin": (f"{OURS}/tb2pd_cb-pdout_pin", "base"), "base, box of 2026-11-05": (f"{OURS}/tb2_cb-base", "base"),
            "base, box of 2026-12-09": (f"{OURS}/tb2pdr_cb-base", "base"), "pdout_rot15, KL-matched random edit": (f"{OURS}/tb2pdr_cb-pdout_rot15", "base, box of 2026-12-09"),
            "pdout_rot1, norm-matched random edit": (f"{OURS}/tb2pdr_cb-pdout_rot1", "base, box of 2026-12-09"),
            "pdout_s36capall, L36 row capped at the pin, layers 0-63": (f"{OURS}/tb2pdz_cb-pdout_s36capall", "base"),   # label: its harbor job, the label of the base run it is compared with
            "Will: base": (f"{WILL}/tb2_cb-base_cap", None), "Will: G9 steering A3, α 3.61": (f"{WILL}/tb2_cb-a3_cap", "Will: base"),
            "Will: G9 steering, α 1.80": (f"{WILL}/tb2_cb-a3half_cap", "Will: base"), "Will: random, KL-matched α": (f"{WILL}/tb2_cb-rand_cap", "Will: base")}
    trials = {}
    for label, (job, _) in JOBS.items():
        trials[label] = {}
        for path in sorted(Path(job).glob("*/result.json")):
            r = json.load(open(path))
            rewards = r["verifier_result"]["rewards"] if r["verifier_result"] else None
            trials[label][r["task_name"]] = dict(reward=rewards["reward"] if rewards else None, exception=r["exception_info"]["exception_type"] if r["exception_info"] else None,
                                                 cut=(path.parent / "trial.log").read_text(errors="replace").count("hit max_tokens limit"), calls=sum(len(x["completion_token_ids"]) for x in r["agent_result"]["rollout_details"]) if r["agent_result"] else 0)   # no agent result: the environment never started
        assert len(trials[label]) == 89, (label, len(trials[label]))
    passed = lambda label, task: trials[label][task]["reward"] == 1   # a trial with no reward counts as not passed
    arms = {}
    for label, x in trials.items():
        k = sum(passed(label, task) for task in x)
        low, high = wilson(k, len(x))
        arms[label] = dict(job=JOBS[label][0], k=k, n=len(x), low=low, high=high, unscored=sum(v["reward"] is None for v in x.values()), cut=sum(v["cut"] for v in x.values()), cut_trials=sum(v["cut"] > 0 for v in x.values()), calls=sum(v["calls"] for v in x.values()), exceptions=dict(collections.Counter(v["exception"] for v in x.values() if v["exception"])))
    pairs = {}
    for label, (_, base) in JOBS.items():   # each against its base run: tasks only one of the two passes, and the two-sided sign test on them
        if base is None: continue
        assert set(trials[label]) == set(trials[base])
        won = sorted(task for task in trials[base] if passed(label, task) and not passed(base, task))
        lost = sorted(task for task in trials[base] if passed(base, task) and not passed(label, task))
        n = len(won) + len(lost)
        finished = [task for task in trials[base] if "AgentTimeoutError" not in (trials[base][task]["exception"], trials[label][task]["exception"])]   # tasks neither arm timed out on
        pairs[label] = dict(base=base, finished=dict(n=len(finished), base=sum(passed(base, task) for task in finished), row=sum(passed(label, task) for task in finished)), won=won, lost=lost, p=min(1, 2 * sum(math.comb(n, i) for i in range(min(len(won), len(lost)) + 1)) / 2 ** n))
    json.dump(dict(arms=arms, pairs=pairs), open(ACTS / "tbench.json", "w"), indent=1)
    show_table(["arm", "passed [95%]", "unscored", "calls kept / cut at max_tokens (trials with a cut call)", "exceptions", "passes base fails", "fails base passes", "sign test p", "neither timed out: row, base of n"], [[label, f"{a['k']}/{a['n']} = {100 * a['k'] / a['n']:.1f} [{100 * a['low']:.1f}, {100 * a['high']:.1f}]", a["unscored"], f"{a['calls']} / {a['cut']} ({a['cut_trials']})", a["exceptions"]] + ([len(pairs[label]["won"]), len(pairs[label]["lost"]), f"{pairs[label]['p']:.2g}", "{row}, {base} of {n}".format(**pairs[label]["finished"])] if label in pairs else ["", "", "", ""]) for label, a in arms.items()])
