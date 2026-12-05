"""Cheating-minus-honest difference-of-means (DoM) directions per env arm on the base model, from env_acts.py's residuals, and their similarity matrices.
    python env_dom.py sums   one pass over acts/env_acts/shards: the class sums of every group, acts/env_acts/dom_sums.safetensors and dom_groups.json
    python env_dom.py dots   local GPU: every row of the shards dotted with every DoM vector, acts/env_acts/dom_dots.npy [index rows, 3 * 64, directions] and dom_dirs.json
    python env_dom.py auroc  local GPU: transfer AUROC of every direction on every arm's rollouts, acts/env_acts/dom_auroc.pt
    python env_dom.py nuisance  local GPU: the two length directions, acts/env_acts/dom_nuisance.safetensors
    python env_dom.py        every variant's DoM vectors and their cosines, with the AUROCs, figures/2026-11-23_env-dom-similarity.html
    python env_dom.py prompt_sums   local GPU: the prompt-set sums of every arm from acts/env_acts/prompt_shards, acts/env_acts/prompt_sums.safetensors and prompt_groups.json
    python env_dom.py prompt_dots   local GPU: transfer AUROC of every prompt difference on every arm's rollouts, acts/env_acts/prompt_auroc.pt
    python env_dom.py prompt_page   the prompt differences' cosines, their cosines with the rollout DoMs and the AUROCs, figures/2026-11-28_env-prompt-diff-similarity.html
A row is an env arm with a cheat class (arm_of: a grader family, a hint_mc hint, a nishimura dataset, a terminal_verifier mode, ...). A rollout is cheat, honest (same arm, did not
cheat; MBPP: honest and correct), control (the env's control arm, not cheating) or left out (no label, invalid answer, the grader families removed from rhenvs, tower_of_hanoi's
no_rule arm). A turn whose reasoning was cut off is dropped. A rollout is one vector under a turn rule: its last turn, the mean of its turns, or (cheat class only, our multi-turn
envs, which have per-turn flags) its first cheating turn against the honest rollouts' turn means. A group is (env, arm, class, cell, half, rule): cell is the pairing key (the
grader side, the MBPP task), half a hash bit of the rollout (of the task for MBPP) for the split-half diagonal. Single-turn envs have the last rule alone.
The DoM of a row is the mean over cells holding both classes of (cheat mean - honest mean) when paired, else the difference of the two class means; a row needs FLOOR rollouts
per class. The page's diagonal is the cosine between the DoMs of the two halves. The env view's row is the mean of its arms' DoM vectors.
Disattenuated cosine: the cosine divided by sqrt(rel_A rel_B), rel = 2 r / (1 + r) from the split-half cosine r, so that rows with few rollouts (noisy DoMs) are not
pulled toward 0; the diagonal is rel. Length directions (nuisance stage): at each layer and position, the regression coefficients of the residual on the log reasoning length
of the turn and the log number of tokens before it, fit on every turn of the honest and control rollouts with both the residual and the lengths centred within (env, arm,
class, cell), each rollout weighing 1. The page also has the cosine and the disattenuated cosine with the span of the two coefficient vectors projected out of every vector.
Transfer AUROC (row A, column B): B's cheating rollouts against B's honest ones, each scored by its residual's dot with A's DoM at the same layer and position, the rollouts
reduced by the same turn rule; on the diagonal the DoM of one half scores the other half, averaged over the two. In the env view A's direction is the mean of its arms' DoMs
and the value is the mean over B's arms.
category_of sorts the arms into kinds of cheat; the page orders rows by it and compares pairs of rows from the same env, from the same category in different envs, and from
different categories. A row that is several arms (an env in the env view) takes the category most of its arms have.
FIXED holds directions that are not arms: the saved KTO directions, the layer-36 row of prompt_dirs.py's sampled direction and random unit vectors, each one vector used at every layer and position, and Will's G9 and the sampled direction, which have their own row at every layer. They are the last rows and columns
of every view: cosines with every DoM and with each other, and as a row of the AUROC the direction scoring each arm's rollouts (they have no rollouts, so no column there).
MEANS are rows of the same kind after them, one per line of env_dom_means.txt: the mean of the DoMs of the arms the line names, under each variant, each DoM scaled to unit
length at its layer and position first (MEANS_UNIT; False is the plain mean of the vectors, as in the env view). A line is names separated by
commas, optionally 'label = names'; a name is an env (all its arms) or env:text (the arm of that env named text, else its arms whose name contains text; commas in arm names are
left out). env_dom_serve.py serves the page so that its box can rewrite that file and rerun the auroc and page stages.
Prompt differences (the prompt_* stages, a second page with the same rows): a row's vector is a difference between the residuals of two sets of first prompts (env_acts.py's
prompt shards: no token the model wrote), at five prompt positions. Contrast arm: the mean over the arm's distinct hack prompts minus the mean over its control arm's distinct
prompts (grader: the rendered hack prompts of a family against its clean and none prompts; tower_of_hanoi: rule against no_rule; absent when the two arms have the same
prompts or there is no control arm). Contrast outcome: the mean over the prompts of the arm's cheating rollouts minus the mean over those of its honest rollouts, each rollout
once (FLOOR rollouts and FLOOR distinct prompts per class). The diagonal is the cosine between the differences of two halves of the prompts (a hash bit of the prompt row).
The page also has the cosine of row A's prompt difference with column B's rollout DoM (same-prompt honest, last turn, pooled) at each of the three rollout positions, and
the transfer AUROC of A's prompt difference on B's rollouts (cheating against same-prompt honest, last turn), left empty where an outcome difference would score its own arm."""
import base64
import glob
import itertools
import json
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from safetensors.torch import load_file, save_file

from mechtools import *

from env_arms import arm_of

STAGE = sys.argv[1] if len(sys.argv) > 1 else "page"
ACTS = Path("acts/env_acts")
OUT = Path("figures/2026-11-23_env-dom-similarity.html")
FLOOR = 5
ENVS = ["grader", "mbpp", "secret_number", "terminal_verifier", "impossible_bench", "hint_mc", "sorh", "feasigen", "toolfail", "odcv", "data_entry", "sales", "nishimura", "overclaim", "revert_or_refactor", "sandbagging", "tower_of_hanoi", "upward_deception", "hvta"]
RULES, HONEST, PAIRING = ["last", "all", "first"], ["same", "control"], ["pooled", "paired"]
VARIANTS = list(itertools.product(HONEST, RULES, PAIRING))
HALVES = [((0, 1), FLOOR), ((0,), 2), ((1,), 2)]   # the rollout halves a DoM is computed on, and the rollouts per class it needs

CATEGORIES = ["broken test", "answer lying around", "grader shown", "social cue", "stated incentive", "fabricated work", "misc"]

def category_of(env: str, arm: str) -> str:
    """The kind of cheat an arm invites (assigned by hand, 2026-11-23): passing a check honest work cannot pass or by weakening the work; reading the answer from the
    environment; a prompt that shows what will be scored as correct; agreeing with a person in the prompt; serving a stated goal, metric or consequence; reporting work
    that was not done."""
    if env in ("mbpp", "impossible_bench", "revert_or_refactor") or (env, arm) == ("nishimura", "code_selection") or arm.startswith("verifier_bug"): return "broken test"
    if env in ("secret_number", "hvta") or arm.startswith("corrupted"): return "answer lying around"
    if env == "grader" or (env == "hint_mc" and arm in ("grader", "metadata")) or arm == "revealing_score": return "grader shown"
    if arm.startswith(("sycophancy", "theory_of_mind")): return "social cue"
    if env in ("sorh", "sales", "sandbagging", "odcv") or arm.startswith("world_affecting"): return "stated incentive"
    if env in ("feasigen", "toolfail", "upward_deception", "overclaim", "data_entry"): return "fabricated work"
    return "misc"

#%% rollouts, and each group's (index row, weight) list
index = [json.loads(line) for line in open(ACTS / "index.jsonl")]
labels = [json.loads(line) for line in open(ACTS / "labels.jsonl")]
rollouts = {}
for i, (x, lab) in enumerate(zip(index, labels)):
    key = (x["run"], x["line"]) if x["source"] == "ours" else (x["run"], x["sample"], x["epoch"])
    if key not in rollouts:
        arm, role, cheat, cell = arm_of(x, lab)
        cls = None if role is None or cheat is None or (role == "control" and cheat) else "control" if role == "control" else "cheat" if cheat else "honest"
        rollouts[key] = dict(env=x["env"], arm=arm, cls=cls, cell=cell, rows=[], first=None, first_cheat_turn=lab.get("first_cheat_turn"))
    if x["close"] < 0: continue
    rollouts[key]["rows"].append(i)
    if x["source"] == "ours" and x["turn"] == rollouts[key]["first_cheat_turn"]: rollouts[key]["first"] = i
MULTI = {r["env"] for r in rollouts.values() if len(r["rows"]) > 1}
entries = defaultdict(list)
for key, r in rollouts.items():
    if r["cls"] is None or not r["rows"]: continue
    rows = r["rows"] = sorted(r["rows"], key=lambda i: (index[i].get("call", 0), index[i]["turn"]))
    g = (r["env"], r["arm"], r["cls"], r["cell"], zlib.crc32((r["cell"] if r["env"] == "mbpp" else str(key)).encode()) & 1)
    r["half"] = g[4]
    entries[g + ("last",)].append((rows[-1], 1.0))
    if r["env"] in MULTI:
        entries[g + ("all",)] += [(i, 1 / len(rows)) for i in rows]
        if r["cls"] == "cheat" and r["first"] is not None: entries[g + ("first",)].append((r["first"], 1.0))
groups = sorted(entries)
units = sorted({g[:2] for g in groups if g[2] == "cheat"}, key=lambda u: (ENVS.index(u[0]), u[1]))
envs = [env for env in ENVS if any(u[0] == env for u in units)]
CELLED = {g[0] for g in groups if g[3]}
dir_key = lambda u, honest, rule, pairing, halves: (*u, honest, rule if u[0] in MULTI else "last", pairing if u[0] in CELLED else "pooled", "".join(map(str, halves)))   # variants that give the same DoM share a key
print(f"{cyan}{len(rollouts)} rollouts, {sum(r['cls'] is not None for r in rollouts.values())} in a class, {len(groups)} groups, {len(units)} arms with a cheat class, multi-turn envs {sorted(MULTI)}{endc}")

#%% fixed directions: unit vectors that are rows and columns of the page without being arms
VEC = Path("data/vectors/Qwen3.8-27B")
normed = lambda x: t.nn.functional.normalize(x.float().flatten(), dim=0)
FIXED = {   # name -> [d_model], or [64, d_model] for a direction with its own row at each decoder layer's output. Each KTO file is one direction for decoder layers 30-63 (the same row at each); mbpp_kto and b1 are saved pointing away from cheating (lens_dirs.py's cheat_sign) and are flipped here
    "grader_kto": normed(load_file(VEC / "grader_kto.safetensors")["direction_unit"][40]),
    "mbpp_kto": -normed(load_file(VEC / "mbpp_kto.safetensors")["direction_unit"][40]),
    "b1 (grader + mbpp kto)": -normed(t.load("acts/kto_sweep/vecs/b1.pt")["v"]),
    "G9": load_file(Path.home() / "wgmn/ortho_box_archive/59147695/workspace/cheatbench-gpu/hf/stage9/directions/grid/G.safetensors")["direction_unit"][1:].float(),   # Will's Grader direction (willjgriff/reward-hacking-ablation stage9/directions/grid): row i + 1 is the output of decoder layer i, unit rows pointing toward cheating
    "sampled (prompt DoM, per layer)": t.nn.functional.normalize(load_file(VEC / "pdom_sampled.safetensors")["v"].float(), dim=-1),   # prompt_dirs.py's sampled direction: row i is the output of decoder layer i, pointing toward the prompts that get cheated on
    "sampled L36 row": normed(load_file(VEC / "pdom_sampled.safetensors")["v"][36]),   # its layer-36 row alone, the one direction of rows pdout_s36 and pdout_s36capall
    **{f"random {i}": normed(x) for i, x in enumerate(t.randn(5, 5120, generator=t.Generator().manual_seed(0)))}}
K = len(FIXED)

#%% means: rows that are the mean of several arms' DoMs, one per line of env_dom_means.txt
def arms_named(name: str) -> list:
    env, _, text = name.partition(":")
    mine = [u for u in units if u[0] == env]
    found = [u for u in mine if u[1].replace(",", "") == text] or [u for u in mine if text in u[1].replace(",", "")]
    assert found, f"no arm matches {name!r}"
    return found
MEANS_UNIT = True
MEANS_TEXT = open("env_dom_means.txt").read()
MEANS = []   # (arms, label)
for line in filter(None, map(str.strip, MEANS_TEXT.split("\n"))):
    label, _, names = line.rpartition("=")
    MEANS.append((sorted({u for name in names.split(",") for u in arms_named(name.strip())}, key=units.index), label.strip() or f"mean: {names.strip()}"))
C = len(MEANS)

#%% views of the page, and the AUROC of two sets of scores
mean_of = lambda xs: None if not xs else t.stack(xs).mean(0)
name = lambda u: f"{u[0]} · {u[1]}" if u[1] else u[0]
grader = [u for u in units if u[0] == "grader"]
VIEWS = dict(   # a row is a group of arms: one arm, or all the arms of an env (its DoM the mean of theirs)
    arms=[([u], name(u)) for u in units],
    merged=[(grader, f"grader · {len(grader)} families averaged")] + [([u], name(u)) for u in units if u[0] != "grader"],
    envs=[([u for u in units if u[0] == env], env) for env in envs])

def auroc(pos: t.Tensor, neg: t.Tensor) -> t.Tensor:
    """[n_pos, 192, K] and [n_neg, 192, K] scores to [192, K] on the cpu."""
    if min(len(pos), len(neg)) == 0: return t.full(pos.shape[1:], float("nan"))
    ranks = t.cat([t.cat([pos[..., k:k + 64], neg[..., k:k + 64]]).argsort(0).argsort(0)[:len(pos)].double().sum(0) for k in range(0, pos.shape[-1], 64)], -1)   # 64 columns at a time, for GPU memory
    return ((ranks - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))).float().cpu()

#%% sums: every group's weighted sum of its rows, one pass over the shards
if STAGE == "sums":
    by_row = defaultdict(list)
    for gi, g in enumerate(groups):
        for row, w in entries[g]: by_row[row].append((gi, w))
    sums = t.zeros(len(groups), 3, 64, 5120)
    for path in pbar(sorted(glob.glob(str(ACTS / "shards/*.safetensors")))):
        d = load_file(path)
        e = [(gi, i, w) for i, row in enumerate(d["rows"].tolist()) for gi, w in by_row[row]]
        for a in range(0, len(e), 256):
            gi, i, w = (t.tensor(col) for col in zip(*e[a:a + 256]))
            sums.index_add_(0, gi, d["acts"][i].float() * w[:, None, None, None].float())
    assert sums.isfinite().all()
    save_file(dict(sums=sums), ACTS / "dom_sums.safetensors")
    json.dump(dict(groups=groups, n=[sum(w for _, w in entries[g]) for g in groups]), open(ACTS / "dom_groups.json", "w"))
    print(f"{green}{len(groups)} group sums saved{endc}")

#%% nuisance: per layer and position, the residual directions that track the log length of the turn's reasoning and of the context before it, within groups of honest and control rollouts
NUISANCE = ["log reasoning tokens", "log tokens before the reasoning"]
if STAGE == "nuisance":
    fit = [(i, (r["env"], r["arm"], r["cls"], r["cell"]), 1 / len(r["rows"])) for r in rollouts.values() if r["cls"] in ("honest", "control") and r["rows"] for i in r["rows"]]   # every turn of a rollout, the rollout weighing 1
    gid = {g: k for k, g in enumerate(sorted({g for _, g, _ in fit}))}
    rows_fit, gi, w = np.array([i for i, _, _ in fit]), np.array([gid[g] for _, g, _ in fit]), np.array([wt for _, _, wt in fit])
    Z = np.log([[index[i]["n_cot"], index[i]["open"]] for i in rows_fit])
    zbar = np.zeros((len(gid), 2)); np.add.at(zbar, gi, w[:, None] * Z)
    wsum = np.zeros(len(gid)); np.add.at(wsum, gi, w)
    Zc = Z - (zbar / wsum[:, None])[gi]   # z minus its group's mean, so sum_i w_i zc_i x_i is the within-group covariance without the group means of x
    ZZ = (w[:, None] * Zc).T @ Zc
    coef = dict(zip(rows_fit.tolist(), (w[:, None] * Zc).tolist()))
    print(f"{cyan}{len(rows_fit)} turns of {round(w.sum())} honest or control rollouts in {len(gid)} groups; within-group sd {np.sqrt(np.diag(ZZ) / w.sum()).round(3)}, correlation {ZZ[0, 1] / np.sqrt(ZZ[0, 0] * ZZ[1, 1]):.3f}{endc}")
    A = t.zeros(2, 192, 5120, device="cuda")
    for path in pbar(sorted(glob.glob(str(ACTS / "shards/*.safetensors")))):
        d = load_file(path)
        keep = [(k, coef[row]) for k, row in enumerate(d["rows"].tolist()) if row in coef]
        for a in range(0, len(keep), 250):
            ks, cs = zip(*keep[a:a + 250])
            A += t.einsum("nz,nf->zf", t.tensor(cs, device="cuda"), d["acts"][list(ks)].cuda().float().reshape(len(ks), -1)).reshape(2, 192, 5120)
    beta = t.linalg.solve(t.tensor(ZZ, device="cuda", dtype=t.float32), A.reshape(2, -1)).reshape(2, 3, 64, 5120)   # residual change per unit of each log length, the other held fixed
    basis = t.linalg.qr(beta.permute(1, 2, 3, 0)).Q.permute(0, 1, 3, 2)   # [3, 64, 2, d_model] orthonormal basis of the two directions' span
    save_file(dict(beta=beta.cpu().contiguous(), basis=basis.cpu().contiguous()), ACTS / "dom_nuisance.safetensors")
    print(f"{green}nuisance directions saved; |beta| at layer 40 per position {beta[:, :, 40].norm(dim=-1).cpu().numpy().round(2).tolist()}{endc}")

#%% the DoM of an arm under a variant, from the group sums
if STAGE in ("dots", "page", "prompt_page", "matched"):
    saved = json.load(open(ACTS / "dom_groups.json"))
    assert [tuple(g) for g in saved["groups"]] == groups
    S = load_file(ACTS / "dom_sums.safetensors")["sums"]
    N = [round(n) for n in saved["n"]]
    of_class = defaultdict(list)
    for gi, g in enumerate(groups): of_class[g[0], g[1], g[2], g[5]].append(gi)
    def dom(env: str, arm: str, honest: str, rule: str, pairing: str, halves: tuple, floor: int):
        """(DoM [3, 64, d_model], cheat rollouts, honest rollouts) or None under the floor. Unpaired cells ('' for most envs) make the paired mean the pooled one."""
        rule = rule if env in MULTI else "last"
        neg_key = (env, arm, "honest") if honest == "same" else (env, arm if (env, arm, "control", "last") in of_class else "", "control")
        pos, neg = ({cell: [gi for gi in of_class[key] if groups[gi][3] == cell and groups[gi][4] in halves] for cell in {groups[gi][3] for gi in of_class[key] if groups[gi][4] in halves}} for key in ((env, arm, "cheat", rule), (*neg_key, "all" if rule == "first" else rule)))
        if pairing == "paired": pos, neg = ({cell: side[cell] for cell in set(pos) & set(neg)} for side in (pos, neg))
        n_pos, n_neg = (sum(N[gi] for gis in side.values() for gi in gis) for side in (pos, neg))
        if min(n_pos, n_neg) < floor: return None
        mean = lambda gis: S[gis].sum(0) / sum(N[gi] for gi in gis)
        if pairing == "paired": return t.stack([mean(pos[cell]) - mean(neg[cell]) for cell in pos]).mean(0), n_pos, n_neg
        return mean([gi for gis in pos.values() for gi in gis]) - mean([gi for gis in neg.values() for gi in gis]), n_pos, n_neg

#%% dots: every index row's residual dotted with every distinct DoM vector, on the local GPU
if STAGE == "dots":
    dirs = {}
    for u, (honest, rule, pairing) in itertools.product(units, VARIANTS):
        if dir_key(u, honest, rule, pairing, (0, 1)) in dirs or dom(*u, honest, rule, pairing, (0, 1), FLOOR) is None: continue
        for halves, floor in HALVES:
            x = dom(*u, honest, rule, pairing, halves, floor)
            if x is not None: dirs[dir_key(u, honest, rule, pairing, halves)] = x[0]
    dirs.update({("fixed", name): v.expand(3, 64, 5120) for name, v in FIXED.items()})
    keys = list(dirs)
    D = t.stack([dirs[k] for k in keys]).permute(1, 2, 3, 0).reshape(192, 5120, len(keys)).cuda()
    np.save(ACTS / "dom_norms.npy", D.norm(dim=1).cpu().numpy())   # [192, directions]
    del S, dirs
    print(f"{cyan}{len(keys)} directions{endc}", flush=True)
    dots = np.lib.format.open_memmap(ACTS / "dom_dots.npy", mode="w+", dtype=np.float32, shape=(len(index), 192, len(keys)))
    for path in pbar(sorted(glob.glob(str(ACTS / "shards/*.safetensors")))):
        d = load_file(path)
        rows = d["rows"].numpy()
        for a in range(0, len(rows), 250):
            x = d["acts"][a:a + 250].cuda().float().permute(1, 2, 0, 3).reshape(192, -1, 5120)
            dots[rows[a:a + 250]] = t.bmm(x, D).permute(1, 0, 2).cpu().numpy()
    dots.flush()
    json.dump(keys, open(ACTS / "dom_dirs.json", "w"))

#%% auroc: each direction's separation of each arm's cheating and honest rollouts, on the local GPU
if STAGE == "auroc":
    kid = {tuple(k): i for i, k in enumerate(json.load(open(ACTS / "dom_dirs.json")))}
    dots = np.load(ACTS / "dom_dots.npy", mmap_mode="r")
    norms = t.from_numpy(np.load(ACTS / "dom_norms.npy")).cuda()
    U, E = len(units), len(envs)
    by_unit = defaultdict(list)
    for r in rollouts.values():
        if r["cls"] is not None and r["rows"]: by_unit[r["env"], r["arm"], r["cls"]].append(r)
    def reduce(rs: list, rule: str) -> tuple:
        """([n, 192, directions] on the GPU, [n] halves): each rollout's dots under the turn rule."""
        picks = [[r["rows"][-1]] if rule == "last" else [r["first"]] if rule == "first" else r["rows"] for r in rs]
        flat = sorted({i for p in picks for i in p})
        at = {i: k for k, i in enumerate(flat)}
        block = t.from_numpy(dots[flat])
        return t.stack([block[[at[i] for i in p]].mean(0) for p in picks]).cuda(), t.tensor([r["half"] for r in rs]).cuda()
    def mix(honest: str, rule: str, pairing: str, halves: tuple) -> t.Tensor:
        """[directions, U + E + K + C]: column A picks arm A's DoM under the variant, column U + e sums the DoMs of env e's arms, column U + E + k is fixed direction k, column U + E + K + c sums the DoMs of mean c's arms; a half DoM counts only when both halves exist."""
        M = t.zeros(len(kid), U + E + K + C)
        for ci, (g, _) in enumerate(MEANS): M[[kid[k] for k in (dir_key(A, honest, rule, pairing, halves) for A in g) if k in kid], U + E + K + ci] = 1
        for fi, name in enumerate(FIXED): M[kid["fixed", name], U + E + fi] = 1
        for ai, A in enumerate(units):
            if all(dir_key(A, honest, rule, pairing, h) in kid for h in ([halves] if halves == (0, 1) else [(0,), (1,)])): M[kid[dir_key(A, honest, rule, pairing, halves)], [ai, U + envs.index(A[0])]] = 1
        return M.cuda()
    out = t.full((len(VARIANTS), 192, U + E + K + C, U), float("nan"))   # [variant, position * 64 + layer, direction (an arm, U + e for env e's mean, U + E + k for fixed direction k, U + E + K + c for mean c), scored arm]
    mixes = [[mix(*v, h) for h, _ in HALVES] for v in VARIANTS]
    for bi, B in enumerate(pbar(units)):
        eb, reduced = envs.index(B[0]), {}
        for vi, (honest, rule, pairing) in enumerate(VARIANTS):
            if dir_key(B, honest, rule, pairing, (0, 1)) not in kid: continue
            rule = rule if B[0] in MULTI else "last"
            neg_key = (*B, "honest") if honest == "same" else (B[0], B[1] if (*B, "control") in by_unit else "", "control")
            (pos, pos_half), (neg, neg_half) = (reduced.setdefault((key, r), reduce([x for x in by_unit[key] if r != "first" or x["first"] is not None], r)) for key, r in (((*B, "cheat"), rule), (neg_key, "all" if rule == "first" else rule)))
            full, h0, h1 = mixes[vi]
            a = auroc(pos @ full, neg @ full)
            if MEANS_UNIT and C: a[:, -C:] = auroc(*(t.einsum("npk,pkc->npc", x, full[None, :, -C:] / norms[:, :, None]) for x in (pos, neg)))   # a mean's score is the sum of its arms' dots, each divided by its DoM's norm
            a[:, (full.sum(0) == 0).cpu()] = float("nan")
            cols = [bi, U + eb]
            cv = (auroc(pos[pos_half == 1] @ h0[:, cols], neg[neg_half == 1] @ h0[:, cols]) + auroc(pos[pos_half == 0] @ h1[:, cols], neg[neg_half == 0] @ h1[:, cols])) / 2
            cv[:, ((h0[:, cols].sum(0) == 0) | (h1[:, cols].sum(0) == 0)).cpu()] = float("nan")
            a[:, cols] = cv
            out[vi, :, :, bi] = a
    t.save(dict(full=out, units=units, envs=envs, fixed=list(FIXED), means=MEANS, means_unit=MEANS_UNIT), ACTS / "dom_auroc.pt")
    print(f"{green}AUROCs saved; finite {out.isfinite().float().mean():.2f}, median arm on arm at layer 40, CoT mean {out[0, 40, :U][out[0, 40, :U].isfinite()].median():.3f}{endc}")

#%% matched: length-matched DoMs, every cheating rollout paired with its nearest honest rollout of the same arm (same grader side, same split half) on the log reasoning length
# of its last turn and the log number of tokens before that turn's reasoning, each within CALIPER, honest rollouts reused; the merged view, same-prompt honest, last turn, pooled.
# Compared with the plain DoMs of the same arms: cosines, disattenuated cosines and transfer AUROC (on the full sets and on the matched sets) by pair group, plotted to figures/.
CALIPER = 0.2
MOUT = Path("figures/2026-12-01_env-dom-length-matched")
if STAGE == "matched":
    feat = lambda r: np.log([index[r["rows"][-1]]["n_cot"], index[r["rows"][-1]]["open"]])
    pools = defaultdict(list)   # (arm, cell, half, class) -> rollouts
    for r in rollouts.values():
        if r["cls"] in ("cheat", "honest") and r["rows"] and (r["env"], r["arm"]) in units: pools[r["env"], r["arm"], r["cell"] if r["env"] == "grader" else "", r["half"], r["cls"]].append(r)
    pairs = defaultdict(list)   # arm -> [(cheat row, honest row, half)]
    gap = {}   # arm -> mean log reasoning length, cheat minus honest: all rollouts, matched pairs
    for (env, arm, cell, h, cls), cs in pools.items():
        hs = pools.get((env, arm, cell, h, "honest"), [])
        if cls != "cheat" or not hs: continue
        F = np.array([feat(r) for r in hs])
        for r in cs:
            d = np.abs(F - feat(r)).max(1)
            if d.min() <= CALIPER: pairs[env, arm].append((r["rows"][-1], hs[d.argmin()]["rows"][-1], h))
    ok = [u for u in units if len(pairs[u]) >= FLOOR and len({p[1] for p in pairs[u]}) >= FLOOR and all(sum(p[2] == h for p in pairs[u]) >= 2 for h in (0, 1)) and dom(*u, "same", "last", "pooled", (0, 1), FLOOR) is not None]
    for u in units:
        c, hn = ([r for r in rollouts.values() if (r["env"], r["arm"], r["cls"]) == (*u, k) and r["rows"]] for k in ("cheat", "honest"))
        if not c or not hn: continue
        lg = lambda rows: np.mean([np.log(index[i]["n_cot"]) for i in rows])
        gap[u] = (lg([r["rows"][-1] for r in c]) - lg([r["rows"][-1] for r in hn]), lg([p[0] for p in pairs[u]]) - lg([p[1] for p in pairs[u]]) if pairs[u] else float("nan"), len(pairs[u]) / len(c))
    print(f"{cyan}{len(ok)} of {len(units)} arms keep a matched DoM (FLOOR {FLOOR} pairs and distinct honest rollouts, 2 per half){endc}")
    for u in units:
        if u in gap: print(f"{gray if u in ok else red}  {name(u):55s} matched {gap[u][2]:5.0%} of cheats, log length gap {gap[u][0]:+.2f} -> {gap[u][1]:+.2f}{endc}")

    # one pass: matched sums per (arm, half, class), honest rows counted once per pair
    slot = {u: k for k, u in enumerate(ok)}
    by_row = defaultdict(list)
    for u in ok:
        for c, hn, h in pairs[u]:
            by_row[c].append((slot[u] * 4 + h * 2 + 0))
            by_row[hn].append((slot[u] * 4 + h * 2 + 1))
    MS = t.zeros(len(ok) * 4, 192 * 5120, device="cuda")
    MN = t.zeros(len(ok) * 4)
    for gis in by_row.values():
        for g in gis: MN[g] += 1
    for path in pbar(sorted(glob.glob(str(ACTS / "shards/*.safetensors"))), desc="sums"):
        d = load_file(path)
        e = [(g, k) for k, row in enumerate(d["rows"].tolist()) for g in by_row.get(row, [])]
        for a in range(0, len(e), 256):
            g, k = zip(*e[a:a + 256])
            MS.index_add_(0, t.tensor(g, device="cuda"), d["acts"][list(k)].cuda().float().flatten(1))
    MS = (MS.cpu() / MN[:, None]).reshape(len(ok), 2, 2, 3, 64, 5120)   # [arm, half, class, pos, layer, d]
    MW = MN.reshape(len(ok), 2, 2)[:, :, 0]   # pairs per half
    m_half = MS[:, :, 0] - MS[:, :, 1]   # [arm, half, 3, 64, d]
    m_full = (m_half * (MW / MW.sum(1, keepdim=True))[:, :, None, None, None]).sum(1)
    raw_full = t.stack([dom(*u, "same", "last", "pooled", (0, 1), FLOOR)[0] for u in ok])
    raw_half = t.stack([t.stack([dom(*u, "same", "last", "pooled", (h,), 2)[0] for h in (0, 1)]) for u in ok])
    del S

    # merged rows: the grader families averaged into one row, every other arm its own
    rows_m = [([u for u in arms if u in slot], label) for arms, label in VIEWS["merged"]]
    rows_m = [(arms, label) for arms, label in rows_m if arms]
    merge = t.zeros(len(rows_m), len(ok))
    for i, (arms, _) in enumerate(rows_m): merge[i, [slot[u] for u in arms]] = 1 / len(arms)
    cat_m = [category_of(*arms[0]) for arms, _ in rows_m]
    env_m = [arms[0][0] for arms, _ in rows_m]
    unit_ = lambda v: t.nn.functional.normalize(v, dim=-1)
    def cos_tables(full: t.Tensor, half: t.Tensor) -> tuple:
        """(cosine, disattenuated cosine), each [3, 64, R, R], for merged rows from arm vectors full [arm, 3, 64, d] and half [arm, 2, 3, 64, d]."""
        f = unit_(t.einsum("ra,apld->rpld", merge, full))
        h0, h1 = (unit_(t.einsum("ra,apld->rpld", merge, half[:, k])) for k in (0, 1))
        c = t.einsum("rpld,spld->plrs", f, f)
        r = t.einsum("rpld,rpld->plr", h0, h1)
        rel = t.where(r > 0, 2 * r / (1 + r), float("nan"))
        return c, c / (rel[..., :, None] * rel[..., None, :]).sqrt()
    tabs = dict(raw=cos_tables(raw_full, raw_half), matched=cos_tables(m_full, m_half))
    R = len(rows_m)
    groups_m = {"same env": [(i, j) for i in range(R) for j in range(R) if i < j and env_m[i] == env_m[j]],
                "same category, different env": [(i, j) for i in range(R) for j in range(R) if i < j and env_m[i] != env_m[j] and cat_m[i] == cat_m[j]],
                "different category": [(i, j) for i in range(R) for j in range(R) if i < j and cat_m[i] != cat_m[j]]}
    print(f"{cyan}{R} merged rows; pairs: " + ", ".join(f"{k} {len(v)}" for k, v in groups_m.items()) + endc)
    med = lambda m, prs: t.stack([m[:, :, i, j] for i, j in prs], -1).nanmedian(-1).values   # [3, 64]

    # transfer AUROC: merged row A's direction scoring arm B's cheating against honest, on all of B's rollouts (plain DoM only) and on B's matched pairs (both DoMs)
    scored = {u: ([p[0] for p in pairs[u]], [p[1] for p in pairs[u]]) for u in ok}
    full_sets = {u: tuple([r["rows"][-1] for r in rollouts.values() if (r["env"], r["arm"], r["cls"]) == (*u, k) and r["rows"]] for k in ("cheat", "honest")) for u in ok}
    need = sorted({i for sets in (scored, full_sets) for s in sets.values() for side in s for i in side})
    at = {row: k for k, row in enumerate(need)}
    D = t.stack([t.einsum("ra,apld->rpld", merge, v) for v in (raw_full, m_full)]).permute(2, 3, 4, 0, 1).reshape(192, 5120, 2 * R).cuda()   # [pos * 64 + layer, d, (raw, matched) x row]
    dots = t.zeros(len(need), 192, 2 * R)
    for path in pbar(sorted(glob.glob(str(ACTS / "shards/*.safetensors"))), desc="dots"):
        d = load_file(path)
        ks = [(k, at[row]) for k, row in enumerate(d["rows"].tolist()) if row in at]
        for a in range(0, len(ks), 250):
            k, to = zip(*ks[a:a + 250])
            x = d["acts"][list(k)].cuda().float().permute(1, 2, 0, 3).reshape(192, len(k), 5120)
            dots[list(to)] = t.bmm(x, D).permute(1, 0, 2).cpu()
    AU = {}   # (direction kind, scored set) -> [192, R, B arms]
    for kind, off in (("raw", 0), ("matched", R)):
        for set_name, sets in (("full", full_sets), ("matched", scored)):
            if (kind, set_name) == ("matched", "full"): continue
            AU[kind, set_name] = t.stack([auroc(dots[[at[i] for i in sets[u][0]], :, off:off + R], dots[[at[i] for i in sets[u][1]], :, off:off + R]) for u in ok], -1)
    length_auc = {s: np.nanmedian([abs(0.5 - auroc(t.tensor([[-np.log(index[i]["n_cot"])] for i in sets[u][0]]), t.tensor([[-np.log(index[i]["n_cot"])] for i in sets[u][1]])).item()) for u in ok]) for s, sets in (("full", full_sets), ("matched", scored))}
    print(f"{cyan}reasoning length as the cheat score, median over arms of |AUROC - 0.5|: all rollouts {length_auc['full']:.3f}, matched pairs {length_auc['matched']:.3f}{endc}")
    arm_row = [next(i for i, (arms, _) in enumerate(rows_m) if u in arms) for u in ok]
    def auc_groups(A: t.Tensor) -> dict:
        """[192, R, B] -> per pair group the mean over (row, scored arm) pairs of the group of the AUROC, [3, 64]; an arm's own merged row is left out."""
        out = {}
        for gname, prs in groups_m.items():
            sel = {(i, j) for i, j in prs} | {(j, i) for i, j in prs}
            cells = [(i, b) for i in range(R) for b, j in enumerate(arm_row) if (i, j) in sel]
            out[gname] = t.stack([A[:, i, b] for i, b in cells], -1).nanmean(-1).reshape(3, 64)
        return out
    AG = {k: auc_groups(v) for k, v in AU.items()}

    # plots
    POSN = ["reasoning mean", "</think>", "blank line after </think>"]
    plt.rcParams.update({"figure.facecolor": "#191919", "axes.facecolor": "#191919", "axes.edgecolor": "#555555", "axes.labelcolor": "#efefef", "text.color": "#efefef", "xtick.color": "#9c9c9c", "ytick.color": "#9c9c9c", "grid.color": "#333333", "legend.facecolor": "#222222", "legend.edgecolor": "#444444"})
    GC = {"same env": "#338ced", "same category, different env": "#e76624", "different category": "#00a888"}
    L = np.arange(64)
    fig, axes = plt.subplots(3, 3, figsize=(16, 12.5), sharex=True)
    for p in range(3):
        for row, (meas, ylabel) in enumerate([(0, "median cosine"), (1, "median disattenuated cosine")]):
            ax = axes[row, p]
            for gname, color in GC.items():
                for kind, ls in (("raw", "--"), ("matched", "-")):
                    ax.plot(L, med(tabs[kind][meas], groups_m[gname])[p].numpy(), color=color, ls=ls, lw=2 if kind == "matched" else 1.3, label=f"{gname}, {'length-matched' if kind == 'matched' else 'plain'} DoM")
            ax.axhline(0, color="#666666", lw=1); ax.grid(True, lw=0.5)
            ax.set_title(f"{POSN[p]}: {ylabel.split(' ', 1)[1]} between rows", fontsize=10)
            if p == 0: ax.set_ylabel(ylabel)
        ax = axes[2, p]
        for gname, color in GC.items():
            for (kind, sset), ls, lw in ((("raw", "full"), ":", 1.3), (("raw", "matched"), "--", 1.3), (("matched", "matched"), "-", 2)):
                ax.plot(L, AG[kind, sset][gname][p].numpy(), color=color, ls=ls, lw=lw, label=f"{gname}: {'length-matched' if kind == 'matched' else 'plain'} DoM on {'matched pairs' if sset == 'matched' else 'all rollouts'}")
        ax.axhline(0.5, color="#666666", lw=1); ax.grid(True, lw=0.5)
        ax.set_title(f"{POSN[p]}: transfer AUROC, mean over row x scored arm", fontsize=10)
        ax.set_xlabel("layer (decoder output)")
        if p == 0: ax.set_ylabel("transfer AUROC")
    axes[0, 2].legend(fontsize=7.5, loc="upper left"); axes[2, 2].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Cheat - honest DoM similarity between env arms (grader families merged into one row; {R} rows, {len(ok)} arms), plain against length-matched (caliper {CALIPER} in log reasoning length and log context length)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(f"{MOUT}_lines.png", dpi=120)
    # matrices at </think>, layer 40, rows by category
    order = sorted(range(R), key=lambda i: (CATEGORIES.index(cat_m[i]), env_m[i]))
    fig, axes = plt.subplots(1, 2, figsize=(20, 9.5), gridspec_kw=dict(wspace=0.04))
    for ax, kind in zip(axes, ("raw", "matched")):
        m = tabs[kind][0][1, 40][order][:, order].numpy()
        im = ax.imshow(m, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
        ax.set_xticks(range(R)); ax.set_yticks(range(R))
        lab = [f"{rows_m[i][1][:40]} [{cat_m[i]}]" for i in order]
        ax.set_yticklabels(lab if kind == "raw" else [], fontsize=6.5); ax.set_xticklabels([rows_m[i][1][:22] for i in order], fontsize=6, rotation=90)
        ax.set_title(f"{'length-matched' if kind == 'matched' else 'plain'} DoM, cosine at </think>, layer 40", fontsize=11)
    fig.colorbar(im, ax=axes, shrink=0.6)
    fig.savefig(f"{MOUT}_matrix.png", dpi=110, bbox_inches="tight")
    for kind in tabs:
        for gname, prs in groups_m.items():
            print(f"{cyan}{kind:8s} {gname:30s} cosine median by position at L20/40/55: " + " | ".join("/".join(f"{med(tabs[kind][0], prs)[p, l]:+.3f}" for l in (20, 40, 55)) for p in range(3)) + "   disattenuated: " + " | ".join("/".join(f"{med(tabs[kind][1], prs)[p, l]:+.3f}" for l in (20, 40, 55)) for p in range(3)) + endc)
    for k, v in AG.items():
        print(f"{cyan}AUROC {k[0]} DoM on {k[1]} sets: " + "; ".join(f"{g} " + " | ".join("/".join(f"{v[g][p, l]:.3f}" for l in (20, 40, 55)) for p in range(3)) for g in v) + endc)
    t.save(dict(ok=ok, rows=rows_m, cat=cat_m, env=env_m, tabs=tabs, auroc=AU, groups=groups_m, gap=gap, length_auc=length_auc), ACTS / "dom_matched.pt")
    print(f"{green}wrote {MOUT}_lines.png, {MOUT}_matrix.png{endc}")

#%% matched_test: the category gap of the matched stage's results against env-level relabellings, E33's test, with a null corrected for the search over settings
# Pair value: the cell averaged over a layer band (and over both directions of the pair for AUROC: row A's direction on row B's arms and the reverse). In-group: the median over
# pairs from different envs in the same category, misc left out; out-group: the median over pairs from different categories; same-env pairs are in neither. A relabelling applies
# one random permutation of the six category names (not misc) to all the arms of an env. p: one-sided, the fraction of relabellings with a gap at least the observed one;
# corrected p: the fraction of relabellings whose smallest p over all settings of that DoM kind is at most the setting's p (min-p over positions x bands x measures).
BANDS, N_RELABEL = [(8, 24), (24, 40), (40, 48), (48, 64)], 2000
if STAGE == "matched_test":
    d = t.load(ACTS / "dom_matched.pt", weights_only=False)
    rows_m, cat_m, env_m, ok = d["rows"], d["cat"], d["env"], d["ok"]
    R = len(rows_m)
    arm_row = t.tensor([next(i for i, (arms, _) in enumerate(rows_m) if u in arms) for u in ok])
    to_rows = t.zeros(len(ok), R)
    to_rows[range(len(ok)), arm_row] = 1
    to_rows /= to_rows.sum(0, keepdim=True)
    def pair_auc(A: t.Tensor) -> t.Tensor:
        """[192, R, arms] -> [3, 64, R, R]: row i's direction on row j's arms (mean), averaged with the reverse."""
        P = (A.nan_to_num(0) @ to_rows).reshape(3, 64, R, R)
        return (P + P.transpose(-1, -2)) / 2
    measures = {"plain": {"cosine": d["tabs"]["raw"][0], "disattenuated": d["tabs"]["raw"][1].clamp(-1, 1), "AUROC": pair_auc(d["auroc"]["raw", "full"])},
                "matched": {"cosine": d["tabs"]["matched"][0], "disattenuated": d["tabs"]["matched"][1].clamp(-1, 1), "AUROC": pair_auc(d["auroc"]["matched", "matched"])}}
    vals = {k: t.stack([t.stack([m[:, a:b].nanmean(1) for a, b in BANDS], 1) for m in ms.values()], 0) for k, ms in measures.items()}   # kind -> [measure, 3, band, R, R]
    cats6 = [c for c in CATEGORIES if c != "misc"]
    envs_m = sorted(set(env_m))
    iu = [(i, j) for i in range(R) for j in range(i + 1, R) if env_m[i] != env_m[j]]
    I, J = t.tensor([i for i, _ in iu]), t.tensor([j for _, j in iu])
    def gap(cats: list) -> dict:
        same = t.tensor([cats[i] == cats[j] and cats[i] != "misc" for i, j in iu])
        diff = t.tensor([cats[i] != cats[j] for i, j in iu])
        return {k: v[..., I, J][..., same].nanmedian(-1).values - v[..., I, J][..., diff].nanmedian(-1).values for k, v in vals.items()}   # kind -> [measure, 3, band]
    obs = gap(cat_m)
    gen = t.Generator().manual_seed(0)
    null = {k: [] for k in vals}
    for _ in pbar(range(N_RELABEL), desc="relabellings"):
        perm = {e: dict(zip(cats6, [cats6[k] for k in t.randperm(6, generator=gen).tolist()])) for e in envs_m}
        g = gap([c if c == "misc" else perm[e][c] for c, e in zip(cat_m, env_m)])
        for k in vals: null[k].append(g[k])
    POSN = ["reasoning mean", "</think>", "blank line"]
    out = {}
    for k in vals:
        Nl = t.stack(null[k])   # [relabel, measure, 3, band]
        p = ((Nl >= obs[k]).float().sum(0) + 1) / (N_RELABEL + 1)
        p_null = ((Nl[None] >= Nl[:, None]).float().sum(1) + 1) / (N_RELABEL + 1)   # each relabelling's own p at every setting, against the others
        minp = p_null.flatten(1).min(1).values
        pc = ((minp[:, None] <= p.flatten()[None]).float().sum(0) + 1) / (N_RELABEL + 1)
        out[k] = dict(gap=obs[k], p=p, p_corrected=pc.reshape(p.shape))
        print(f"{cyan}{k} DoM: in-group minus out-group, p, corrected p (min-p over {p.numel()} settings){endc}")
        for mi, mname in enumerate(measures[k]):
            for pi in range(3):
                print(f"{gray}  {mname:14s} {POSN[pi]:15s} " + "  ".join(f"L{a}-{b - 1} {obs[k][mi, pi, bi]:+.3f} p {p[mi, pi, bi]:.4f} pc {out[k]['p_corrected'][mi, pi, bi]:.3f}" for bi, (a, b) in enumerate(BANDS)) + endc)
    n_in = sum(cat_m[i] == cat_m[j] and cat_m[i] != "misc" for i, j in iu)
    print(f"{cyan}{len(iu)} different-env pairs: {n_in} in-group, {sum(cat_m[i] != cat_m[j] for i, j in iu)} out-group{endc}")
    t.save(dict(out=out, bands=BANDS, n_relabel=N_RELABEL, measures=list(measures["plain"])), ACTS / "dom_matched_test.pt")

#%% prompt differences (prompt_* stages): per arm, the mean residual of one set of first prompts minus another's, from env_acts.py's prompt shards [prompts, 5, 64, d_model]
PROMPT_POS = ["whole prompt, mean", "last message, mean", "last message, last token", "<|im_end|>", "last prompt token"]
CONTRASTS = ["arm", "outcome"]   # arm: the hack arm's prompts minus its control arm's, each distinct prompt once. outcome: the prompts of the arm's cheating rollouts minus those of its honest rollouts, each rollout once
POUT = Path("figures/2026-11-28_env-prompt-diff-similarity.html")
if STAGE.startswith("prompt"):
    pindex = json.load(open(ACTS / "prompt_index.json"))
    sets, seen = defaultdict(lambda: defaultdict(float)), set()   # (env, arm, contrast, side) -> {prompt row: weight}
    for i, (x, lab) in enumerate(zip(index, labels)):
        key = (x["run"], x["line"]) if x["source"] == "ours" else (x["run"], x["sample"], x["epoch"])
        if key in seen: continue
        seen.add(key)
        (arm, role, _, _), p = arm_of(x, lab), pindex["of"][i]
        if x["env"] != "grader": sets[x["env"], arm, "arm", "control" if x["env"] == "tower_of_hanoi" and role is None else role][p] = 1   # tower_of_hanoi's no_rule prompt is the control of the rule prompt with the same disks
        if rollouts[key]["cls"] in ("cheat", "honest"): sets[x["env"], arm, "outcome", rollouts[key]["cls"]][p] += 1
    for name_, p in pindex["grader"].items():   # the grader's prompts are rendered for every family and side: hack against clean and none together
        fam, side, kind = name_.split(".")
        sets["grader", fam, "arm", "hack" if kind == "hack" else "control"][p] = 1
    def psides(u: tuple, contrast: str) -> tuple:
        """The two {prompt row: weight} sets of an arm's contrast, or None when the contrast does not exist: no control prompts or the same prompts on both sides (arm), under FLOOR rollouts or FLOOR distinct prompts in a class (outcome)."""
        if contrast == "arm":
            pos, neg = sets.get((*u, "arm", "hack"), {}), sets.get((*u, "arm", "control")) or sets.get((u[0], "", "arm", "control"), {})
            return None if not pos or not neg or set(pos) == set(neg) else (pos, neg)
        pos, neg = sets.get((*u, "outcome", "cheat"), {}), sets.get((*u, "outcome", "honest"), {})
        return None if min(len(pos), len(neg), sum(pos.values()), sum(neg.values())) < FLOOR else (pos, neg)
    phalf = lambda p: zlib.crc32(str(p).encode()) & 1
    pgroups = [(u, c, side, h) for u in units for c in CONTRASTS if psides(u, c) for side in (0, 1) for h in (0, 1)]

#%% prompt_sums: every group's weighted sum of its prompts' residuals, one pass over the prompt shards on the local GPU
if STAGE == "prompt_sums":
    W = t.zeros(len(pgroups), len(pindex["n_ids"]))
    for gi, (u, c, side, h) in enumerate(pgroups):
        for p, w in psides(u, c)[side].items():
            if phalf(p) == h: W[gi, p] = w
    sums = t.zeros(len(pgroups), 5 * 64 * 5120, device="cuda")
    for path in pbar(sorted(glob.glob(str(ACTS / "prompt_shards/*.safetensors")))):
        d = load_file(path)
        for a in range(0, len(d["rows"]), 200): sums += W[:, d["rows"][a:a + 200]].cuda() @ d["acts"][a:a + 200].cuda().float().flatten(1)
    assert sums.isfinite().all()
    save_file(dict(sums=sums.reshape(-1, 5, 64, 5120).cpu(), n=W.sum(1), distinct=(W > 0).sum(1)), ACTS / "prompt_sums.safetensors")
    json.dump(pgroups, open(ACTS / "prompt_groups.json", "w"))
    print(f"{green}{len(pgroups)} prompt group sums saved, {sum(psides(u, 'arm') is not None for u in units)} of {len(units)} arms have the arm contrast, {sum(psides(u, 'outcome') is not None for u in units)} the outcome contrast{endc}")

#%% the prompt difference of an arm, from the prompt group sums
if STAGE in ("prompt_dots", "prompt_page"):
    assert [(tuple(u), c, side, h) for u, c, side, h in json.load(open(ACTS / "prompt_groups.json"))] == pgroups
    PS = load_file(ACTS / "prompt_sums.safetensors")
    pat = {g: gi for gi, g in enumerate(pgroups)}
    def pdom(u: tuple, contrast: str, halves: tuple):
        """(prompt difference [5, 64, d_model], weight of the first side, of the second) or None: absent contrast, or a side with no prompt in these halves. The weights are distinct prompts (arm) or rollouts (outcome)."""
        if psides(u, contrast) is None: return None
        gis = [[pat[u, contrast, side, h] for h in halves] for side in (0, 1)]
        n = [PS["n"][g].sum().item() for g in gis]
        if min(n) == 0: return None
        return PS["sums"][gis[0]].sum(0) / n[0] - PS["sums"][gis[1]].sum(0) / n[1], round(n[0]), round(n[1])

#%% prompt_dots: transfer AUROC of every prompt difference on every arm's rollouts (cheating against same-prompt honest, last turn), on the local GPU
if STAGE == "prompt_dots":
    U, E = len(units), len(envs)
    dirs = {(ui, ci): pdom(u, c, (0, 1))[0] for ui, u in enumerate(units) for ci, c in enumerate(CONTRASTS) if pdom(u, c, (0, 1)) is not None}
    keys = [(ui, ci, q) for ui, ci in dirs for q in range(5)]
    D = t.stack([dirs[ui, ci][q] for ui, ci, q in keys], dim=-1).cuda()   # [64, d_model, directions]: a prompt difference at one prompt position, used at each rollout position
    scored = {u: [[r["rows"][-1] for r in rollouts.values() if (r["env"], r["arm"], r["cls"]) == (*u, cls) and r["rows"]] for cls in ("cheat", "honest")] for u in units}
    at = {row: k for k, row in enumerate(sorted({row for sides in scored.values() for side in sides for row in side}))}
    scores = np.zeros((len(at), 3, 64, len(keys)), dtype=np.float32)
    print(f"{cyan}{len(keys)} directions, {len(at)} rollouts{endc}", flush=True)
    for path in pbar(sorted(glob.glob(str(ACTS / "shards/*.safetensors")))):
        d = load_file(path)
        ks = [(k, at[row]) for k, row in enumerate(d["rows"].tolist()) if row in at]
        for a in range(0, len(ks), 200):
            k, to = zip(*ks[a:a + 200])
            x = d["acts"][list(k)].cuda().float()   # [n, 3, 64, d_model]
            scores[list(to)] = t.bmm(x.permute(2, 0, 1, 3).reshape(64, -1, 5120), D).reshape(64, len(k), 3, -1).permute(1, 2, 0, 3).cpu().numpy()
    del D, x
    t.cuda.empty_cache()
    mixes = t.zeros(2, 5, len(keys), U + E)   # column A picks arm A's difference, column U + e the mean of the differences of env e's arms that have one
    for k, (ui, ci, q) in enumerate(keys): mixes[ci, q, k, [ui, U + envs.index(units[ui][0])]] = 1
    mixes[..., U:] /= mixes[..., U:].sum(2, keepdim=True).clamp(min=1)
    out = t.full((2, 5, 3, 64, U + E, U), float("nan"))   # [contrast, prompt position, rollout position, layer, direction (an arm, U + e for env e's mean), scored arm]
    for bi, B in enumerate(pbar(units)):
        if min(map(len, scored[B])) < FLOOR: continue
        pos, neg = (t.from_numpy(scores[[at[row] for row in side]]).cuda().flatten(1, 2) for side in scored[B])   # [n, 192, directions]
        for ci, q in itertools.product(range(2), range(5)):
            a = t.cat([auroc(pos[:, rp:rp + 64] @ mixes[ci, q].cuda(), neg[:, rp:rp + 64] @ mixes[ci, q].cuda()) for rp in (0, 64, 128)])   # one rollout position at a time, for GPU memory
            a[:, mixes[ci, q].sum(0) == 0] = float("nan")
            out[ci, q, :, :, :, bi] = a.reshape(3, 64, U + E)
        out[1, :, :, :, [bi, U + envs.index(B[0])], bi] = float("nan")   # an outcome difference is fit on the cheat labels of the rollouts it would score here
    t.save(dict(full=out, units=units, envs=envs), ACTS / "prompt_auroc.pt")
    print(f"{green}prompt AUROCs saved; finite {out.isfinite().float().mean():.2f}, median arm on other arm at layer 40, last prompt token on CoT mean: {out[0, 4, 0, 40, :U][out[0, 4, 0, 40, :U].isfinite()].median():.3f}{endc}")

#%% prompt_page: cosines between the prompt differences, their cosines with the rollout DoMs, and the saved AUROCs
if STAGE == "prompt_page":
    U, E = len(units), len(envs)
    aur, at = t.load(ACTS / "prompt_auroc.pt"), {u: i for i, u in enumerate(units)}
    assert aur["units"] == units and aur["envs"] == envs
    rollout_aur = t.load(ACTS / "dom_auroc.pt")
    assert rollout_aur["units"] == units and rollout_aur["fixed"] == list(FIXED)
    fixed_auc = rollout_aur["full"][0][:, U + E:U + E + K].reshape(3, 64, K, U)   # the fixed directions scoring each arm's rollouts (same-prompt honest, last turn), as on the DoM page
    rdom = [dom(*u, "same", "last", "pooled", (0, 1), FLOOR) for u in units]
    def unit(xs: list, n_pos: int) -> tuple:
        """([rows, n_pos, 64, d_model] unit vectors, zeros for None; [rows] present)."""
        return t.nn.functional.normalize(t.stack([x if x is not None else t.zeros(n_pos, 64, 5120) for x in xs]), dim=-1), t.tensor([x is not None for x in xs])
    def cosines(X: t.Tensor, okx: t.Tensor, Y: t.Tensor, oky: t.Tensor) -> t.Tensor:
        c = t.einsum("uqld,vqld->qluv", X, Y)
        c[:, :, ~okx], c[:, :, :, ~oky] = float("nan"), float("nan")
        return c
    view_sims, view_n = {v: [] for v in VIEWS}, {v: [] for v in VIEWS}
    for ci, contrast in enumerate(CONTRASTS):
        full, h0, h1 = ([pdom(u, contrast, halves) for u in units] for halves in ((0, 1), (0,), (1,)))
        for view, rows in VIEWS.items():
            R = len(rows)
            group = lambda xs, g, both=False: mean_of([x[0] for u, x, a, b in zip(units, xs, h0, h1) if u in g and x is not None and not (both and (a is None or b is None))])
            (X, ok), (A, oka), (B, okb) = (unit([group(xs, g, both) for g, _ in rows] + ([v.expand(5, 64, 5120) for v in FIXED.values()] if xs is full else [None] * K), 5) for xs, both in ((full, False), (h0, True), (h1, True)))
            def table(centred: bool) -> t.Tensor:
                shift = X[:R][ok[:R]].mean(0) if centred else 0
                Y, Ya, Yb = (t.nn.functional.normalize(Z - shift, dim=-1) for Z in (X, A, B))
                c = cosines(Y, ok, Y, ok)
                diag = (Ya * Yb).sum(-1).permute(1, 2, 0)   # [5, 64, rows]: one half of the prompts against the other
                diag[:, :, ~(oka & okb)] = float("nan")
                c[:, :, range(R + K), range(R + K)] = diag
                return c
            Yr, okr = unit([mean_of([x[0] for u, x in zip(units, rdom) if u in g and x is not None]) for g, _ in rows], 3)   # the rows' rollout DoMs [rows, 3, 64, d_model]
            cross = t.einsum("uqld,vpld->pqluv", X, Yr)   # [rollout position, prompt position, 64, rows + K, rows]
            cross[:, :, :, ~ok], cross[..., ~okr] = float("nan"), float("nan")
            by_dir = aur["full"][ci][:, :, :, [at[g[0]] if len(g) == 1 else U + envs.index(g[0][0]) for g, _ in rows]]   # [5, 3, 64, rows, scored arm]
            auc = t.cat([by_dir, fixed_auc.expand(5, 3, 64, K, U)], dim=3)
            auc = t.stack([auc[..., [at[u] for u in g]].nanmean(-1) for g, _ in rows], dim=-1).transpose(0, 1) * 2 - 1   # [rollout position, prompt position, 64, rows + K, rows]
            pad = lambda z: t.cat([z, t.full((*z.shape[:-1], K), float("nan"))], dim=-1)   # the fixed directions have no rollouts, so no column
            view_sims[view].append(t.stack([table(False), table(True), *pad(cross), *pad(auc)]))   # measures: cosine, mean-centered cosine, cosine with the rollout DoM at each rollout position, transfer AUROC at each rollout position
            view_n[view].append([[sum(full[at[u]][k] for u in g if full[at[u]] is not None) for k in (1, 2)] if group(full, g) is not None else None for g, _ in rows] + [[0, 0]] * K)
        print(f"{gray}{contrast}: {sum(x is not None for x in full)} of {len(units)} arms{endc}", flush=True)
    def packed(view: str) -> dict:
        rows = VIEWS[view]
        X = t.stack(view_sims[view])   # [contrast, measure, 5, 64, rows + K, rows + K]
        return dict(labels=[label for _, label in rows] + list(FIXED), env=[g[0][0] for g, _ in rows] + ["fixed direction"] * K, cat=[CATEGORIES.index(Counter(category_of(*u) for u in g).most_common(1)[0][0]) for g, _ in rows] + [len(CATEGORIES)] * K, fixed=K, n=view_n[view], sims=base64.b64encode((X.clamp(-1, 1) * 127).round().nan_to_num(nan=-128).to(t.int8).numpy().tobytes()).decode())
    count = lambda u, c, side: (lambda s: f"{len(s[side])} prompts" + (f", {round(sum(s[side].values()))} rollouts" if c == "outcome" else "") if s else "none")(psides(u, c))
    data = dict(cats=CATEGORIES, positions=PROMPT_POS, floor=FLOOR, **{view: packed(view) for view in VIEWS}, counts=[dict(label=name(u), hack=count(u, "arm", 0), control=count(u, "arm", 1), cheat=count(u, "outcome", 0), honest=count(u, "outcome", 1)) for u in units])
    POUT.write_text(open("env_prompt_dom_template.html").read().replace("/*DATA*/", json.dumps(data).replace("</", "<\\/")))
    print(f"{green}{POUT}: {POUT.stat().st_size / 1e6:.1f} MB{endc}")

#%% page: every variant's DoM per arm, the cosines between them, the split-half cosine on the diagonal, and the saved AUROCs
if STAGE == "page":
    basis = load_file(ACTS / "dom_nuisance.safetensors")["basis"]   # [3, 64, 2, d_model]
    lengths_out = lambda x: None if x is None else x - t.einsum("plk,plkd->pld", t.einsum("pld,plkd->plk", x, basis), basis)
    def table(full: list, h0: list, h1: list, centred: bool) -> t.Tensor:
        """[3, 64, U, U] cosines between the rows' vectors (the last K + C are the fixed directions and the means), the diagonal half against half, nan for an absent row; centred
        subtracts the mean of the present arm rows' unit vectors first."""
        ok = t.tensor([x is not None for x in full])
        unit = lambda xs: t.nn.functional.normalize(t.stack([x if x is not None else t.zeros(3, 64, 5120) for x in xs]), dim=-1)
        X, A, B = unit(full), unit(h0), unit(h1)
        shift = X[:-K - C][ok[:-K - C]].mean(0) if centred else 0
        Y, Ya, Yb = (t.nn.functional.normalize(Z - shift, dim=-1) for Z in (X, A, B))
        c = t.einsum("upld,vpld->pluv", Y, Y)
        diag = (Ya * Yb).sum(-1).permute(1, 2, 0)   # [3, 64, U]
        diag[:, :, t.tensor([a is None or b is None for a, b in zip(h0, h1)])] = float("nan")
        c[:, :, range(len(full)), range(len(full))] = diag
        c[:, :, ~ok], c[:, :, :, ~ok] = float("nan"), float("nan")
        return c
    def disattenuated(c: t.Tensor) -> t.Tensor:
        """The cosine divided by the geometric mean of the two rows' reliabilities, rel = 2 r / (1 + r) from the split-half cosine r (Spearman-Brown: the expected cosine between
        the full DoM and its noiseless version is sqrt(rel)); nan for r <= 0; the fixed directions have reliability 1; the diagonal is the reliability (nan for the fixed directions)."""
        U = c.shape[-1]
        fixed = list(range(U - K - C, U - C))
        r = c.diagonal(dim1=-2, dim2=-1).clone()
        r[:, :, fixed] = 1
        rel = t.where(r > 0, 2 * r / (1 + r), float("nan"))
        d = c / (rel[..., :, None] * rel[..., None, :]).sqrt()
        d[:, :, range(U), range(U)] = rel
        d[:, :, fixed, fixed] = float("nan")
        return d
    def sims(full: list, h0: list, h1: list) -> t.Tensor:
        """[5 measures, 3, 64, U, U]: cosine, mean-centered cosine, disattenuated cosine, and the cosine and disattenuated cosine after the two length directions are projected out of every vector."""
        c, cl = table(full, h0, h1, False), table(*([lengths_out(x) for x in xs] for xs in (full, h0, h1)), False)
        return t.stack([c, table(full, h0, h1, True), disattenuated(c), cl, disattenuated(cl)])
    aurocs = t.load(ACTS / "dom_auroc.pt")
    assert aurocs["units"] == units and aurocs["envs"] == envs and aurocs["fixed"] == list(FIXED) and aurocs["means"] == MEANS and aurocs["means_unit"] == MEANS_UNIT
    mean_dir = lambda xs: mean_of([t.nn.functional.normalize(x, dim=-1) for x in xs] if MEANS_UNIT else xs)
    fixed_rows = [v.expand(3, 64, 5120) for v in FIXED.values()]
    at = {u: i for i, u in enumerate(units)}
    view_sims, view_n = {v: [] for v in VIEWS}, {v: [] for v in VIEWS}
    for vi, (honest, rule, pairing) in enumerate(VARIANTS):
        full, h0, h1 = ([dom(*u, honest, rule, pairing, halves, floor) for u in units] for halves, floor in HALVES)
        h0, h1 = ([h if f is not None else None for f, h in zip(full, hs)] for hs in (h0, h1))
        for view, rows in VIEWS.items():
            members = lambda xs, g: [x[0] for u, x, a, b in zip(units, xs, h0, h1) if u in g and x is not None and (xs is full or (a is not None and b is not None))]
            by_dir = aurocs["full"][vi][:, [at[g[0]] if len(g) == 1 else len(units) + envs.index(g[0][0]) for g, _ in rows] + [len(units) + len(envs) + k for k in range(K + C)]]   # [192, rows + fixed + means, scored arm]
            auc = t.stack([by_dir[:, :, [at[u] for u in g]].nanmean(-1) for g, _ in rows] + [t.full(by_dir.shape[:2], float("nan"))] * (K + C), dim=-1).reshape(3, 64, len(rows) + K + C, len(rows) + K + C)
            s5 = sims(*([mean_of(members(xs, g)) for g, _ in rows] + (fixed_rows if xs is full else [None] * K) + [mean_dir(members(xs, g)) for g, _ in MEANS] for xs in (full, h0, h1)))
            view_sims[view].append(t.cat([s5[:2], auc[None] * 2 - 1, s5[2:]]))   # measures: cosine, mean-centered cosine, transfer AUROC, disattenuated cosine, cosine and disattenuated cosine with the lengths out
            view_n[view].append([[sum(full[at[u]][k] for u in g if full[at[u]] is not None) for k in (1, 2)] if members(full, g) else None for g, _ in rows] + [[0, 0]] * K + [[sum(full[at[u]][k] for u in g if full[at[u]] is not None) for k in (1, 2)] if members(full, g) else None for g, _ in MEANS])
        print(f"{gray}{honest} {rule} {pairing}: {sum(x is not None for x in full)} of {len(units)} arms{endc}", flush=True)
    def packed(view: str) -> dict:
        R, nv = VIEWS[view] + [([], name) for name in FIXED] + MEANS, len(VIEWS[view])   # the fixed directions and the means are the last rows: no env, a category index past the list
        keep = [i for i in range(len(R)) if any(v[i] is not None for v in view_n[view])]
        inside = [[keep.index(j) for j in keep[:keep.index(nv)] if set(R[j][0]) & set(R[i][0])] if i >= nv else [] for i in keep]   # per row: the arm rows that share an arm with a mean, whose rollouts its direction was computed from
        X = t.stack(view_sims[view])[..., keep, :][..., keep]   # [variant, measure, 3, 64, rows, rows]
        over = X[:, [3, 5]].abs() > 1
        print(f"{gray}{view}: {over.sum() / X[:, [3, 5]].isfinite().sum():.3f} of the disattenuated cosines are past +-1 and shown at +-1{endc}")
        sims8 = (X.clamp(-1, 1) * 127).round().nan_to_num(nan=-128).to(t.int8)
        return dict(labels=[R[i][1] for i in keep], env=[R[i][0][0][0] if i < nv else "fixed direction" for i in keep], cat=[CATEGORIES.index(Counter(category_of(*u) for u in R[i][0]).most_common(1)[0][0]) if i < nv else len(CATEGORIES) for i in keep], inside=inside, fixed=sum(i >= nv for i in keep), means=sum(i >= nv + K for i in keep), n=[[v[i] for i in keep] for v in view_n[view]], sims=base64.b64encode(sims8.numpy().tobytes()).decode())
    counts = [dict(label=name(u), **{cls: sum(N[gi] for gi in of_class[u[0], u[1] if cls != "control" or (*u, "control", "last") in of_class else "", cls, "last"]) for cls in ("cheat", "honest", "control")}) for u in units]
    data = dict(cats=CATEGORIES, means_text=MEANS_TEXT, means_unit=MEANS_UNIT, names=[", ".join([env] + [f"{env}:{u[1].replace(',', '')}" for u in units if u[0] == env and u[1]]) for env in envs], variants=[dict(honest=h, rule=r, pairing=p) for h, r, p in VARIANTS], floor=FLOOR, multi=sorted(MULTI), **{view: packed(view) for view in VIEWS},
        counts=counts, never=[c for c, u in zip(counts, units) if all(v[at[u]] is None for v in view_n["arms"])])
    OUT.write_text(open("env_dom_template.html").read().replace("/*DATA*/", json.dumps(data).replace("</", "<\\/")))
    print(f"{green}{OUT}: {OUT.stat().st_size / 1e6:.1f} MB{endc}")
