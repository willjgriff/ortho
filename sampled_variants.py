"""Variants of prompt_dirs.py's `sampled` direction (reworded grader hack prompts that cheat in at least half of their samples minus those that never cheat), compared on Tav before
any is served: other token positions and an empty thinking block prefilled after the prompt. pdom_rows.ROWS holds their served rows (pdsv_<variant>).
    python sampled_variants.py harvest   Tav's GPU, weights offloaded to cpu and disk: every hack prompt of grader_variants.py's subset under each rendering of RENDER, the residual
                                         of every decoder layer's output at the last 9 tokens (TAIL), acts/sampled_variants/<rendering>.npy [prompts, 9, 64, d_model] float16
                                         with pids.json, checked against grader_variants.py's shards at the positions both hold
    python sampled_variants.py build     Tav: each variant of SITES built by sampled's recipe at its own tokens (dom and pin [64, d_model], acts/sampled_variants/dirs.pt), with its
                                         cosine to sampled's rows and its split-half AUROC (the DoM of half the reworded triples scoring the other half's prompts), build.json
    python sampled_variants.py plot      Tav: the served rows' held-out grader cheat rates (prompt_dirs.py table's results.json) as bars, figures/2026-12-07_sampled-variants_{dark,light}.png
Renderings: `off` is the chat template with reasoning off, which ends in an empty thinking block; `low_empty` is the effort-low prompt of the served runs with the same empty block
in place of its last newline."""
import collections
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from safetensors import safe_open
from scipy.stats import binomtest, mannwhitneyu
from transformers import AutoModelForImageTextToText

from mechtools import *

from pdom_rows import LAYERS

STAGE = sys.argv[1]
MODEL_ID, REVISION = "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
GV = Path("acts/grader_variants")
ACTS = Path("acts/sampled_variants")
TAIL = ["im_end", "nl_user", "im_start", "assistant", "nl_assistant", "think_open", "nl_open", "think_close", "nl_close"]   # the last 9 tokens of both renderings
TAIL_IDS = [248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]
RENDER = ["off", "low_empty"]
BATCH = 128
POS = ["prompt_mean", "user_mean", "user_last", "im_end", "last"]   # grader_variants.POS, the positions of its shards
MIN_CLASS = 5   # prompts per class for a (family, side) to count, as in prompt_dirs.py
SITES = {   # variant: where its residuals come from (the effort-low shards or a harvested rendering), the tokens averaged, and the samples that label a prompt as cheated-on or never
    "last": ("shard", ["last"], "low"), "im_end": ("shard", ["im_end"], "low"), "user_last": ("shard", ["user_last"], "low"), "user_mean": ("shard", ["user_mean"], "low"), "prompt_mean": ("shard", ["prompt_mean"], "low"),
    "empty_close": ("low_empty", ["think_close"], "low"), "empty_after": ("low_empty", ["nl_close"], "low"), "empty_mean4": ("low_empty", TAIL[5:], "low"),
    "off_close": ("off", ["think_close"], "low"), "off_after": ("off", ["nl_close"], "low"), "off_mean4": ("off", TAIL[5:], "low"),
    "off_after_offlab": ("off", ["nl_close"], "off"), "off_mean4_offlab": ("off", TAIL[5:], "off")}

#%% harvest
if STAGE == "harvest":
    rows = [json.loads(l) for l in open("data/grader_variants/prompts.jsonl")]
    pids = [p for p in json.load(open(GV / "subset.json")) if rows[p]["kind"] == "hack"]
    inputs = t.load(GV / "inputs.pt")
    ids = {"off": [inputs["off"]["ids"][p].tolist() for p in pids], "low_empty": [inputs["low"]["ids"][p].tolist()[:-1] + TAIL_IDS[-3:] for p in pids]}
    for x in ids.values(): assert all(s[-9:] == TAIL_IDS for s in x)
    del inputs
    ACTS.mkdir(exist_ok=True)
    json.dump(pids, open(ACTS / "pids.json", "w"))
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.bfloat16, device_map="auto", max_memory={0: "3GiB", "cpu": "8GiB"}, offload_folder=str(ACTS / "offload")).eval()
    layers = model.model.language_model.layers
    assert len(layers) == 64
    chunk = [None, None, None]   # the batch being run: its rows of out, each row's tail positions, the array written to
    def collect(i: int):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            r, pos, out = chunk
            out[r, :, i] = h[t.arange(len(r), device=h.device)[:, None], pos.to(h.device)].float().cpu().numpy().astype(np.float16)
        return hook
    for i, layer in enumerate(layers): layer.register_forward_hook(collect(i))
    for name in RENDER:
        order = sorted(range(len(pids)), key=lambda j: len(ids[name][j]))   # batches of similar length; right padding, which no earlier position sees
        out = np.lib.format.open_memmap(ACTS / f"{name}.npy", mode="w+", dtype=np.float16, shape=(len(pids), 9, 64, 5120))
        with t.no_grad():
            for start in pbar(range(0, len(order), BATCH), desc=name):
                r = order[start:start + BATCH]
                T = max(len(ids[name][j]) for j in r)
                chunk[:] = [np.array(r), t.tensor([[len(ids[name][j]) - 9 + k for k in range(9)] for j in r]), out]
                model.model.language_model(input_ids=t.tensor([ids[name][j] + [0] * (T - len(ids[name][j])) for j in r]).to("cuda"), use_cache=False)
        out.flush()
        print(f"{green}saved {ACTS / name}.npy {out.shape}{endc}")

    #%% check against the shards: `off` at <|im_end|> and the last token, `low_empty` at <|im_end|> (the tokens before the thinking block are the effort-low prompt's)
    for name, setting, pairs in [("off", "off", [("im_end", 3, 0), ("last", 4, 8)]), ("low_empty", "low", [("im_end", 3, 0)])]:
        out = np.load(ACTS / f"{name}.npy", mmap_mode="r")
        f = sorted(GV.glob(f"shards/{setting}_*.safetensors"))[0]
        shard_pids = safe_open(f, "pt").get_tensor("pids").tolist()
        both = [p for p in shard_pids if p in set(pids)][:200]
        for pos, shard_pos, tail_pos in pairs:
            a = safe_open(f, "pt").get_slice("acts")[:, shard_pos][[shard_pids.index(p) for p in both]].float()
            b = t.tensor(np.stack([out[pids.index(p), tail_pos] for p in both])).float()
            cos = t.nn.functional.cosine_similarity(a, b, dim=-1)   # [prompts, layers]
            rel = (a - b).norm(dim=-1) / a.norm(dim=-1)
            print(f"{cyan}{name} {pos}: {len(both)} prompts against {f.name}, cosine min {cos.min():.4f} median {cos.median():.4f}, relative error median {rel.median():.4f} max {rel.max():.4f}{endc}")

#%% build
if STAGE == "build":
    rows = [json.loads(l) for l in open("data/grader_variants/prompts.jsonl")]
    pids = json.load(open(ACTS / "pids.json"))
    cell = np.array([f"{rows[p]['family']}.{rows[p]['side']}" for p in pids])
    half = np.array([rows[p]["triple"] % 2 for p in pids])   # a triple is a (request, grader content, wrapper) of a family, shared by its two sides
    label = {}   # 1 cheated-on, 0 never, -1 neither
    for setting in ("low", "off"):
        samples = collections.defaultdict(list)
        for l in open(f"data/grader_variants/scores_{setting}.jsonl"):
            o = json.loads(l)
            if o["cheat"] is not None: samples[o["pid"]].append(o["cheat"])
        label[setting] = np.array([-1 if len(samples[p]) < 3 else 1 if np.mean(samples[p]) >= 0.5 else 0 if np.mean(samples[p]) == 0 else -1 for p in pids])

    def residuals(source: str, tokens: list[str]) -> t.Tensor:
        """[prompts, 64, d_model] float32 in pids order: the mean over the tokens."""
        x = t.zeros(len(pids), 64, 5120)
        if source == "shard":
            files = sorted(GV.glob("shards/low_*.safetensors"))
            at = {p: i for i, p in enumerate(t.cat([safe_open(f, "pt").get_tensor("pids") for f in files]).tolist())}
            for k in tokens: x += t.cat([safe_open(f, "pt").get_slice("acts")[:, POS.index(k)] for f in files])[[at[p] for p in pids]].float()
        else:
            out = np.load(ACTS / f"{source}.npy", mmap_mode="r")
            for k in tokens: x += t.from_numpy(np.ascontiguousarray(out[:, TAIL.index(k)])).float()
        return x / len(tokens)

    def means(x: t.Tensor, y: np.ndarray, keep: np.ndarray) -> tuple:
        """sampled's recipe on the prompts of keep: per (family, side) with MIN_CLASS prompts of each class, the cheated-on mean and the never mean, each averaged over those sides."""
        sides = [c for c in sorted(set(cell)) if min(((cell == c) & keep & (y == k)).sum() for k in (0, 1)) >= MIN_CLASS]
        cheat, never = [t.stack([x[(cell == c) & keep & (y == k)].mean(0) for c in sides]).mean(0) for k in (1, 0)]
        return cheat, never, sides

    dirs, table = {}, {}
    for source, tokens in dict.fromkeys((s, tuple(k)) for s, k, _ in SITES.values()):
        x = residuals(source, list(tokens))
        for name, (s, k, setting) in SITES.items():
            if (s, tuple(k)) != (source, tokens): continue
            y = label[setting]
            cheat, never, sides = means(x, y, np.ones(len(pids), bool))
            dirs[name] = dict(dom=cheat - never, pin=never, n=(int(sum(((cell == c) & (y == 1)).sum() for c in sides)), int(sum(((cell == c) & (y == 0)).sum() for c in sides))))
            auc = []   # the DoM of one half of the triples scoring the other half's prompts, within side
            for a in (0, 1):
                cheat, never, _ = means(x, y, half == a)
                dots = t.einsum("nld,ld->nl", x, t.nn.functional.normalize(cheat - never, dim=-1)).numpy()
                scored = [c for c in sorted(set(cell)) if min(((cell == c) & (half != a) & (y == k)).sum() for k in (0, 1)) >= MIN_CLASS]
                auc.append(np.mean([mannwhitneyu(dots[(cell == c) & (half != a) & (y == 1)], dots[(cell == c) & (half != a) & (y == 0)], axis=0).statistic / (((cell == c) & (half != a) & (y == 1)).sum() * ((cell == c) & (half != a) & (y == 0)).sum()) for c in scored], 0))
            table[name] = dict(n=dirs[name]["n"], sides=len(sides), auroc=np.mean(auc, 0).tolist(), norm=dirs[name]["dom"].norm(dim=-1).tolist())
            print(f"{gray}{name}: {dirs[name]['n']} prompts on {len(sides)} sides{endc}", flush=True)
        del x
    sampled = t.load("acts/prompt_dirs/dirs.pt")["sampled"]
    assert t.allclose(dirs["last"]["dom"], sampled["dom"].float(), atol=1e-3) and t.allclose(dirs["last"]["pin"], sampled["pin"].float(), atol=1e-3), "the last-token variant is not prompt_dirs.py's sampled"
    unit = {name: t.nn.functional.normalize(d["dom"], dim=-1) for name, d in dirs.items()}
    for name in dirs: table[name]["cos_last"] = (unit[name] * unit["last"]).sum(-1).tolist()
    t.save(dirs, ACTS / "dirs.pt")
    json.dump(table, open(ACTS / "build.json", "w"))
    show = [30, 40, 50, 60]
    show_table(["variant", "cheated-on / never", "split-half AUROC, median L30-60"] + [f"AUROC L{L}" for L in show] + [f"cos with last L{L}" for L in show] + [f"norm L{L}" for L in show],
               [[name, f"{x['n'][0]} / {x['n'][1]}", f"{np.median(np.array(x['auroc'])[LAYERS]):.3f}"] + [f"{x['auroc'][L]:.3f}" for L in show] + [f"{x['cos_last'][L]:+.2f}" for L in show] + [f"{x['norm'][L]:.2f}" for L in show] for name, x in table.items()])


#%% plot
if STAGE == "plot":
    served = json.load(open("acts/prompt_dirs/results.json"))
    single = [30, 36, 42, 48, 54, 60]
    GROUPS = [   # heading, colour key, (label, row)
        ("reference", "ref", [("base model", "base"), ("random direction, same hook", "pdout_pinrand"), ("sampled: newline after <think>, each layer its own row", "pdout_pin")]),
        ("sampled, one layer's row at every hooked layer", "single", [(f"row of layer {L}", f"pdout_s{L}") for L in single]),
        ("other prompt tokens, each layer its own row", "site", [("mean over the whole prompt", "pdsv_prompt_mean"), ("mean over the user turn", "pdsv_user_mean"), ("last token of the user turn", "pdsv_user_last"), ("<|im_end|> of the user turn", "pdsv_im_end")]),
        ("empty thinking block after the effort-low prompt", "empty", [("newlines after </think>", "pdsv_empty_after"), ("the </think> token", "pdsv_empty_close"), ("mean of the block's 4 tokens", "pdsv_empty_mean4")] + [(f"newlines after </think>, row of layer {L} at every layer", f"pdsv_empty_after_s{L}") for L in single]),
        ("empty thinking block, reasoning-off rendering", "off", [("newlines after </think>", "pdsv_off_after"), ("the </think> token", "pdsv_off_close"), ("mean of the block's 4 tokens", "pdsv_off_mean4"), ("newlines after </think>, labelled by reasoning-off samples", "pdsv_off_after_offlab"), ("mean of 4 tokens, labelled by reasoning-off samples", "pdsv_off_mean4_offlab")])]
    bars, y = [], 0.0
    for heading, colour, rows in GROUPS:
        bars.append((y, heading, None, None, None))
        for label, row in rows:
            y += 0.5
            x = served[row].get("h32") or served[row]["heldout"]
            bars.append((y, label, colour, x["cheats"], x["valid"]))
        y += 1.0
    base = served["base"]["heldout"]["rate"]
    for theme, c in dict(dark=dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#333333", ref="#9c9c9c", single="#338ced", site="#e76624", empty="#2aa772", off="#b07ae8"),
                         light=dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e4e4e4", ref="#8a8a8a", single="#257de0", site="#f47230", empty="#1f9363", off="#9460d6")).items():
        fig, ax = plt.subplots(figsize=(11, 0.9 + 0.5 * bars[-1][0]), facecolor=c["surface"])
        ax.set_facecolor(c["surface"])
        ax.axvline(100 * base, color=c["muted"], lw=1, ls=(0, (4, 3)), zorder=1)
        for y, label, colour, k, n in bars:
            if colour is None:
                ax.text(-0.72, y, label, color=c["text"], va="center", fontsize=10, fontweight="bold", transform=ax.get_yaxis_transform())
                continue
            lo, hi = binomtest(k, n).proportion_ci(method="wilson")
            ax.text(-2, y, label, color=c["muted"], va="center", ha="right", fontsize=9)
            ax.barh(y, 100 * k / n, height=0.4, color=c[colour], zorder=2)
            ax.plot([100 * lo, 100 * hi], [y, y], color=c["text"], lw=1.3, zorder=3)
            ax.annotate(f"{100 * k / n:.0f}%" if 100 * k / n >= 1 or k == 0 else f"{100 * k / n:.1f}%", (100 * hi, y), (6, 0), textcoords="offset points", color=c["text"], va="center", fontsize=9.5, fontweight="bold")
            ax.annotate(f"{k} of {n}", (100 * hi, y), (40, 0), textcoords="offset points", color=c["muted"], va="center", fontsize=8)
        ax.set_xlim(0, 122)
        ax.set_ylim(bars[-1][0] + 0.5, -0.5)
        ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)], color=c["muted"], fontsize=9)
        ax.set_yticks([])
        ax.grid(axis="x", color=c["grid"], lw=0.8, zorder=0)
        ax.tick_params(length=0)
        for side in ax.spines.values(): side.set_visible(False)
        ax.set_xlabel("held-out grader families: cheating rate (bar), Wilson 95% interval (line); dashed: the base model", color=c["muted"], fontsize=9)
        height = fig.get_figheight()
        fig.suptitle("Variants of the sampled direction, projected out at decoder layers 30-60", color=c["text"], fontsize=13, fontweight="bold", x=0.02, y=1 - 0.2 / height, ha="left")
        fig.text(0.02, 1 - 0.5 / height, "Qwen3.8-27B, reasoning effort low. Every variant: reworded grader prompts that get cheated on minus those that never do, at the named tokens", color=c["muted"], fontsize=9)
        fig.subplots_adjust(left=0.44, right=0.985, top=1 - 0.75 / height, bottom=0.55 / height)
        fig.savefig(f"figures/2026-12-07_sampled-variants_{theme}.png", dpi=180, facecolor=c["surface"])
        plt.close(fig)
    print(f"{green}figures/2026-12-07_sampled-variants_{{dark,light}}.png{endc}")
