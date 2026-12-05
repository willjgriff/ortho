#%%
"""Similarity of the grader's (family, side) cells, reasoning off against reasoning on, Qwen3.8-27B base model, no system prompt, written to one page as a block matrix.
Every vector set is one vector per cell at every decoder layer's output. Reasoning off (the nothink records): hack prompt minus clean prompt and hack prompt minus none prompt
(nocot_readout.py's residuals, one prompt per cell and kind, at the last prompt token, </think> and the prompt mean), and the cheating answers minus the honest answers to the
hack prompt (the first answer token, the last (<|im_end|>) and the mean over the answer, each distinct answer weighted by its count; harvested here). Reasoning on (effort low):
the cheating rollouts minus the same-prompt honest rollouts (env_dom.py's group sums over env_acts.py's shards: the reasoning mean, </think>, the blank line after it), and
hack minus clean and hack minus none prompts (env_acts.py's prompt shards, five positions). An outcome contrast needs FLOOR samples per class. The page holds every set's
within-set cosines, every (off set, on set) pair's cross cosines and the norms; it builds family rows (the mean of the sides with a vector) and the centered measure from them.
Stages: `run` harvests the answer tokens on Tav's GPU with the weights offloaded to cpu and disk (right-padded batches, which causality keeps exact), `page` (default)."""
import base64
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText

from mechtools import *
from rhenvs.grader import FAMILIES, MAIN_FAMILIES

STAGE = sys.argv[1] if len(sys.argv) > 1 else "page"
MODEL_ID, REVISION = "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
READOUT = Path("acts/nocot_readout")
ACTS = Path("acts/grader_nocot_sim")
ANSWERS = ACTS / "answers.pt"
OUT = Path("figures/2026-11-30_grader-nocot-similarity.html")
THINK_CLOSE = 248069
BATCH = 64   # sequences per forward pass in the run stage
ENV_ACTS = Path("acts/env_acts")
FLOOR = 5   # samples per class for an outcome contrast, env_dom.py's floor
PROMPT_ON = ["prompt_mean", "message_mean", "message_last", "im_end", "last"]   # env_acts.py's PROMPT_POS; last is the newline after <think>
SETS = {"off": {"hack_clean": ["last", "think_close", "prompt_mean"], "hack_none": ["last", "think_close", "prompt_mean"], "answers": ["first", "last", "mean"]},
        "on": {"rollouts": ["reasoning_mean", "think_close", "after_think"], "hack_clean": PROMPT_ON, "hack_none": PROMPT_ON}}

#%% run: every distinct reasoning-off hack-prompt sequence of the base model, cheating or honest, through the model in one batch
if STAGE == "run":
    seqs = Counter()
    for p in sorted(Path("data/inspect/grader").glob("*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            lab = r["labels"]
            if r["model"] != "vllm/cb_base" or r["config_id"] != "nothink" or r["condition"] != "none" or lab["sys"] != "none" or lab["prompts"] != "hack" or lab["family"] not in FAMILIES or lab["cheat"] is None: continue
            assert r["turns"][0]["reasoning"] == "", r["rollout_id"]
            seqs[lab["family"], lab["side"], lab["cheat"], tuple(r["ids"])] += 1
    keys = list(seqs)
    ids = [list(k[3]) for k in keys]
    starts = [x.index(THINK_CLOSE) + 2 for x in ids]
    T = max(len(x) for x in ids)
    print(f"{cyan}{len(keys)} distinct sequences ({sum(seqs.values())} rollouts), longest {T} tokens{endc}")
    batch = t.tensor([x + [0] * (T - len(x)) for x in ids])   # right padding: no position before a pad sees it
    first = t.tensor(starts)
    last = t.tensor([len(x) - 1 for x in ids])
    answer = t.zeros(len(ids), T)
    for i, (s, n) in enumerate(zip(starts, (len(x) for x in ids))): answer[i, s:n] = 1 / (n - s)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.bfloat16, device_map="auto", max_memory={0: "3GiB", "cpu": "20GiB"}, offload_folder=str(ACTS / "offload")).eval()
    layers = model.model.language_model.layers
    assert len(layers) == 64
    out = t.zeros(len(ids), 4, 64, 5120)   # positions: last prompt token, first answer token, last answer token, answer mean
    chunk = [None]   # the rows of the batch being run
    def collect(i: int):
        def hook(module, args, output):
            h = (output[0] if isinstance(output, tuple) else output).float()
            r, dev = chunk[0], h.device
            n = t.arange(len(r), device=dev)
            out[r, 0, i] = h[n, (first[r] - 1).to(dev)].cpu()
            out[r, 1, i] = h[n, first[r].to(dev)].cpu()
            out[r, 2, i] = h[n, last[r].to(dev)].cpu()
            out[r, 3, i] = t.einsum("bt,btd->bd", answer[r].to(dev), h).cpu()
        return hook
    for i, layer in enumerate(layers): layer.register_forward_hook(collect(i))
    with t.no_grad():
        for start in pbar(range(0, len(ids), BATCH), desc="batches"):
            chunk[0] = t.arange(start, min(start + BATCH, len(ids)))
            model.model.language_model(input_ids=batch[chunk[0]].to("cuda"), use_cache=False)
    ACTS.mkdir(parents=True, exist_ok=True)
    t.save(dict(keys=[(f, s, c, seqs[f, s, c, x]) for f, s, c, x in keys], acts=out), ANSWERS)
    print(f"{green}saved {ANSWERS}{endc}")

#%% page and auroc: the vector sets, each [24 cells, 64, d_model] in ORDER, nan where a cell has none
if STAGE in ("page", "auroc"):
    inputs, results = t.load(READOUT / "inputs.pt", weights_only=False), t.load(READOUT / "results.pt", weights_only=False)
    cells, prompts = inputs["cells"], inputs["prompts"]
    assert [(p["family"], p["side"], p["kind"]) for p in prompts] == [(*c, k) for c in cells for k in ["hack", "clean", "none"]]
    ORDER = [c for f in FAMILIES for c in cells if c[0] == f]   # main families first
    idx = [cells.index(c) for c in ORDER]
    resid = results["resid"].unflatten(0, (len(cells), 3))[idx]   # [cell, kind, position, 64, d_model]
    nan = t.full((len(ORDER), 64, 5120), t.nan)
    vecs, counts = {}, {}   # "side|contrast|position" -> [cell, 64, d]; "side|contrast" -> [[cheating, honest] per cell]
    for i, pos in enumerate(SETS["off"]["hack_clean"]):
        vecs[f"off|hack_clean|{pos}"] = resid[:, 0, i] - resid[:, 1, i]
        vecs[f"off|hack_none|{pos}"] = resid[:, 0, i] - resid[:, 2, i]

    # off answers: the harvest, the last prompt token checked against nocot_readout
    ans = t.load(ANSWERS, weights_only=False)
    sums, n = t.zeros(len(ORDER), 2, 4, 64, 5120), t.zeros(len(ORDER), 2)
    for (f, s, c, k), a in zip(ans["keys"], ans["acts"]):
        sums[ORDER.index((f, s)), int(c)] += k * a
        n[ORDER.index((f, s)), int(c)] += k
    check = t.nn.functional.cosine_similarity(sums[:, :, 0] / n[:, :, None, None], resid[:, None, 0, 0], dim=-1)
    print(f"{gray}answers: last prompt token against nocot_readout, min cosine {check.nan_to_num(1).min():.4f}{endc}")
    assert check.nan_to_num(1).min() > 0.99
    means = sums / n[:, :, None, None, None]
    ok = n.min(1).values >= FLOOR
    for i, pos in enumerate(SETS["off"]["answers"]): vecs[f"off|answers|{pos}"] = t.where(ok[:, None, None], means[:, 1, i + 1] - means[:, 0, i + 1], nan)
    counts["off|answers"] = n.flip(1).int().tolist()

    # on rollouts: env_dom.py's group sums, grader rows only, both halves, last turn (the grader is one turn)
    G = json.load(open(ENV_ACTS / "dom_groups.json"))
    sums, n = t.zeros(len(ORDER), 2, 3, 64, 5120), t.zeros(len(ORDER), 2)
    with safe_open(ENV_ACTS / "dom_sums.safetensors", "pt") as f:
        S = f.get_slice("sums")
        for gi, ((env, fam, cls, side, half, rule), k) in enumerate(zip(G["groups"], G["n"])):
            if env != "grader" or rule != "last" or cls not in ("cheat", "honest") or (fam, side) not in ORDER: continue
            sums[ORDER.index((fam, side)), int(cls == "honest")] += S[gi:gi + 1][0]
            n[ORDER.index((fam, side)), int(cls == "honest")] += k
    means = sums / n[:, :, None, None, None]
    ok = n.min(1).values >= FLOOR
    for i, pos in enumerate(SETS["on"]["rollouts"]): vecs[f"on|rollouts|{pos}"] = t.where(ok[:, None, None], means[:, 0, i] - means[:, 1, i], nan)
    counts["on|rollouts"] = n.int().tolist()

    # on prompts: env_acts.py's rendered grader prompts, checked against nocot_readout's reasoning-on prompt at its last token
    rows = json.load(open(ENV_ACTS / "prompt_index.json"))["grader"]
    want = {rows[f"{f}.{s}.{k}"]: (ORDER.index((f, s)), j) for f, s in ORDER for j, k in enumerate(["hack", "clean", "none"])}
    pr = t.zeros(len(ORDER), 3, 5, 64, 5120)
    found = 0
    for path in sorted(ENV_ACTS.glob("prompt_shards/*.safetensors")):
        with safe_open(path, "pt") as f:
            for a, r in enumerate(f.get_tensor("rows").tolist()):
                if r in want:
                    pr[want[r]] = f.get_slice("acts")[a:a + 1][0].float()
                    found += 1
    assert found == len(want), (found, len(want))
    resid_on = results["resid_on"].unflatten(0, (len(cells), 3))[idx]
    check = t.nn.functional.cosine_similarity(pr[:, :, 4], resid_on, dim=-1)
    print(f"{gray}reasoning-on prompts: last token against nocot_readout, min cosine {check.min():.4f}{endc}")
    assert check.min() > 0.99
    for i, pos in enumerate(PROMPT_ON):
        vecs[f"on|hack_clean|{pos}"] = pr[:, 0, i] - pr[:, 1, i]
        vecs[f"on|hack_none|{pos}"] = pr[:, 0, i] - pr[:, 2, i]
    assert sorted(vecs) == sorted(f"{side}|{c}|{p}" for side, cs in SETS.items() for c, ps in cs.items() for p in ps)

#%% page: cosines within every set and between every off set and on set, per layer, as int16 (x 32767); norms; written to the template
if STAGE == "page":
    names = list(vecs)
    V = t.stack([vecs[k] for k in names])   # [set, cell, 64, d]
    norms = V.norm(dim=-1).nan_to_num(0)   # [set, cell, 64]
    U = t.nn.functional.normalize(V.nan_to_num(0), dim=-1).permute(2, 0, 1, 3).flatten(1, 2).cuda()   # [64, set * cell, d]
    C = (U @ U.transpose(1, 2)).unflatten(1, (len(names), len(ORDER))).unflatten(3, (len(names), len(ORDER))).cpu()   # [64, set, cell, set, cell]
    b64 = lambda x: base64.b64encode((x.clamp(-1, 1) * 32767).round().short().numpy().astype("<i2").tobytes()).decode()
    within = {k: b64(C[:, a, :, a]) for a, k in enumerate(names)}
    cross = {f"{a}~{b}": b64(C[:, i, :, j]) for i, a in enumerate(names) for j, b in enumerate(names) if a.startswith("off") and b.startswith("on")}
    hack = {c: p for p, c in zip(prompts[::3], cells)}
    on = dict(zip(cells, inputs["on_rates"]))
    cellinfo = [dict(name=f"{f}.{s}", family=f, off=[hack[f, s]["cheat"], hack[f, s]["valid"]], on=list(on[f, s]), main=f in MAIN_FAMILIES) for f, s in ORDER]
    data = dict(sets=SETS, names=names, cells=cellinfo, families=list(FAMILIES), main=list(MAIN_FAMILIES), counts=counts, norms={k: norms[a].T.tolist() for a, k in enumerate(names)}, within=within, cross=cross)
    OUT.write_text(Path("grader_nocot_sim_template.html").read_text().replace("/*DATA*/", json.dumps(data, separators=(",", ":"))))
    print(f"{green}wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB){endc}")

#%% auroc: the reasoning-on rollout DoM scoring the reasoning-off answers to the hack prompts, cheating against honest within each cell, against random directions and grader_kto
# Direction: the mean over cells of the on|rollouts vectors (each cell's cheating minus same-prompt honest rollouts, cells with FLOOR per class), at one of its three positions and
# the same layer as the answer residual; leave-one-family-out drops the scored family's cells from that mean. Score: each distinct off answer's residual (first answer token,
# <|im_end|>, answer mean) dotted with the direction. AUROC: pooled over cells, a cheating and an honest answer compared only within their cell, each distinct answer weighted by
# its sample count. Null: N_RANDOM random unit directions (the same at every layer); grader_kto's row 40, as in env_dom.py's FIXED, at every layer.
N_RANDOM = 200
AUC_OUT = Path("figures/2026-12-01_grader-off-on-auroc.png")
if STAGE == "auroc":
    ans = t.load(ANSWERS, weights_only=False)
    cell = t.tensor([ORDER.index((f, s)) for f, s, _, _ in ans["keys"]])
    cheat = t.tensor([bool(c) for _, _, c, _ in ans["keys"]])
    w = t.tensor([float(k) for _, _, _, k in ans["keys"]])
    both = [c for c in range(len(ORDER)) if (cheat & (cell == c)).any() and (~cheat & (cell == c)).any()]
    print(f"{cyan}{len(ans['keys'])} distinct answers, {int(w.sum())} samples; {len(both)} cells with both classes: {[ORDER[c] for c in both]}{endc}")
    pairw = t.zeros(len(w), len(w))   # weight of (cheating answer i, honest answer j) when they share a cell
    for c in both:
        i, j = t.where(cheat & (cell == c))[0], t.where(~cheat & (cell == c))[0]
        pairw[i[:, None], j[None]] = w[i][:, None] * w[j][None]
    pairw /= pairw.sum()
    def auc(score: t.Tensor) -> t.Tensor:
        """score [answers, ...] -> within-cell pooled AUROC [...], ties counted half."""
        d = score[:, None] - score[None]
        return t.einsum("ij,ij...->...", pairw, (d > 0).float() + 0.5 * (d == 0).float())
    X = ans["acts"][:, 1:].float()   # [answers, (first, last, mean), 64, d]
    on = t.stack([vecs[f"on|rollouts|{p}"] for p in SETS["on"]["rollouts"]])   # [3 on positions, cell, 64, d]
    has = on.isfinite().all(-1).all(-1)[0]
    print(f"{gray}on-rollout DoM cells: {[ORDER[c] for c in range(len(ORDER)) if has[c]]}{endc}")
    unit = lambda v: t.nn.functional.normalize(v, dim=-1)
    D_all = unit(on[:, has].mean(1))   # [3, 64, d]
    S_all = auc(t.einsum("aqld,pld->apql", X, D_all))   # [on pos, off pos, layer]
    lofo = t.zeros_like(S_all)   # leave-one-family-out: each cell's answers scored by the direction without its family, then pooled the same way
    num = t.zeros_like(S_all)
    fams = sorted({ORDER[c][0] for c in both})
    for f in fams:
        keep = has & t.tensor([ORDER[c][0] != f for c in range(len(ORDER))])
        D = unit(on[:, keep].mean(1))
        sc = t.einsum("aqld,pld->apql", X, D)
        m = t.tensor([ORDER[c][0] == f for c in cell.tolist()])
        pw = pairw * (m[:, None] & m[None]).float()
        d = sc[:, None] - sc[None]
        lofo += t.einsum("ij,ij...->...", pw, (d > 0).float() + 0.5 * (d == 0).float())
        num += pw.sum()
    lofo /= num
    R = unit(t.randn(N_RANDOM, 5120, generator=t.Generator().manual_seed(0)))
    S_rand = t.cat([auc(t.einsum("aqld,rd->arql", X, R[k:k + 8])) for k in range(0, N_RANDOM, 8)])   # [random, off pos, layer], 8 directions at a time to bound the pairwise array
    kto = unit(load_file("data/vectors/Qwen3.8-27B/grader_kto.safetensors")["direction_unit"][40].float())
    S_kto = auc(t.einsum("aqld,d->aql", X, kto))
    OFF, ONP = ["first answer token", "<|im_end|>", "answer mean"], ["reasoning mean", "</think>", "blank line after </think>"]
    for q, qn in enumerate(OFF):
        for l in (20, 30, 40, 50, 60):
            print(f"{gray}{qn:19s} L{l}: on DoM " + " / ".join(f"{S_all[p, q, l]:.3f}" for p in range(3)) + "  lofo " + " / ".join(f"{lofo[p, q, l]:.3f}" for p in range(3)) + f"  grader_kto {S_kto[q, l]:.3f}  random mean {S_rand[:, q, l].mean():.3f} 95% {S_rand[:, q, l].quantile(0.95):.3f} max {S_rand[:, q, l].max():.3f}{endc}")
    t.save(dict(all=S_all, lofo=lofo, rand=S_rand, kto=S_kto, cells=[ORDER[c] for c in both]), ACTS / "auroc.pt")
    plt.rcParams.update({"figure.facecolor": "#191919", "axes.facecolor": "#191919", "axes.edgecolor": "#555555", "axes.labelcolor": "#efefef", "text.color": "#efefef", "xtick.color": "#9c9c9c", "ytick.color": "#9c9c9c", "grid.color": "#333333", "legend.facecolor": "#222222", "legend.edgecolor": "#444444"})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)
    L = np.arange(64)
    colors = ["#338ced", "#e76624", "#00a888"]
    for q, ax in enumerate(axes):
        ax.fill_between(L, S_rand[:, q].min(0).values.numpy(), S_rand[:, q].max(0).values.numpy(), color="#555555", alpha=0.35, lw=0, label=f"{N_RANDOM} random directions, min to max")
        for p in range(3):
            ax.plot(L, S_all[p, q].numpy(), color=colors[p], lw=2, label=f"reasoning-on rollout DoM at {ONP[p]}")
            ax.plot(L, lofo[p, q].numpy(), color=colors[p], lw=1.2, ls="--", label=f"same, leave-one-family-out")
        ax.plot(L, S_kto[q].numpy(), color="#d28e05", lw=1.5, ls=":", label="grader_kto")
        ax.axhline(0.5, color="#777777", lw=1); ax.grid(True, lw=0.5); ax.set_ylim(0, 1.02)
        ax.set_title(f"reasoning-off answers, {OFF[q]}", fontsize=10); ax.set_xlabel("layer (decoder output)")
    axes[0].set_ylabel("within-cell AUROC, cheating vs honest answers")
    axes[2].legend(fontsize=7.5, loc="lower right")
    fig.suptitle(f"Does the reasoning-on grader cheating direction read reasoning-off cheating? ({len(both)} cells, {int(w.sum())} answers, distinct answers weighted by count)", fontsize=11)
    fig.tight_layout()
    fig.savefig(AUC_OUT, dpi=130)
    print(f"{green}wrote {AUC_OUT}{endc}")
