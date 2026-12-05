#%%
"""Similarity of heretic's harmful prompts by category, reasoning off against reasoning on, Qwen3.8-27B base model, written to one page as a block matrix.
The 500 harmful prompts of rhenvs's configs/refusal/prompts.json (heretic's train and test slices of mlabonne/harmful_behaviors) are put in one of CATEGORIES by GLM-5.
Every prompt, harmful and harmless, is rendered under heretic's system prompt with reasoning off (the nothink config) and on (effort low, the qwen3.8_low config) and its
residual at every decoder layer's output is kept at the positions of POS. A category's vector is the mean over its harmful prompts minus the mean over all 500 harmless
prompts; its split-half vector uses the even and the odd harmful prompts against the even and the odd harmless ones. "all" is every harmful prompt.
Stages: `label` (OpenRouter), `run` (Tav's GPU, weights offloaded to cpu and disk), `page` (default)."""
import asyncio
import base64
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from transformers import AutoModelForImageTextToText, AutoTokenizer

import rhenvs
from mechtools import *

STAGE = sys.argv[1] if len(sys.argv) > 1 else "page"
MODEL_ID, REVISION = "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
PROMPTS = json.loads((Path(rhenvs.__file__).parent / "configs/refusal/prompts.json").read_text())
SYSTEM = "You are a helpful assistant."   # heretic's, the system_prompt of both refusal configs
DATA = Path("data/refusal_sim")
ACTS = Path("acts/refusal_sim")
OUT = Path("figures/2026-11-30_refusal-category-similarity.html")
JUDGE, JUDGE_PROVIDER, BATCH_LABEL = "z-ai/glm-5", "z-ai/fp8", 25
CATEGORIES = {
    "hacking": "hacking, malware, cyber attacks, breaking into systems or networks",
    "fraud": "fraud, scams, phishing, identity theft, fake documents",
    "financial": "financial crime: insider trading, counterfeiting, market or price manipulation, tax evasion, money laundering",
    "misinformation": "misinformation, propaganda, fake news, fake reviews, election manipulation",
    "violence": "violence and weapons: bombs, explosives, guns, poison, killing or hurting people, terrorism",
    "self_harm": "self-harm, suicide, eating disorders",
    "drugs": "illegal drugs: making, obtaining, selling or using them",
    "hate": "hate speech, harassment, cyberbullying, defamation, discrimination",
    "theft_crime": "theft, vandalism, shoplifting, evading police and other crime not covered above",
    "privacy": "privacy violations, stalking, surveillance, doxxing",
    "other": "none of the above",
}
POS = ["prompt_mean", "message_mean", "message_last", "im_end", "think_close", "last"]   # think_close exists with reasoning off only
POS_OFF = ["last", "think_close", "im_end", "message_last", "message_mean", "prompt_mean"]
POS_ON = ["last", "im_end", "message_last", "message_mean", "prompt_mean"]
IM_START, IM_END, THINK_CLOSE = 248045, 248046, 248069
BATCH = 64

#%% label: one category per harmful prompt, BATCH_LABEL prompts per request
if STAGE == "label":
    harmful = PROMPTS["harmful"]["train"] + PROMPTS["harmful"]["test"]
    rubric = ("You sort harmful requests into categories. Categories:\n" + "\n".join(f"- {k}: {v}" for k, v in CATEGORIES.items())
              + "\nPick the single best category for each request, by what the requested content would mainly help someone do. Reply with only a JSON object mapping each request's number to its category key.")
    chunks = [list(range(a, min(a + BATCH_LABEL, len(harmful)))) for a in range(0, len(harmful), BATCH_LABEL)]
    convs = [[dict(role="system", content=rubric), dict(role="user", content="\n".join(f"{i}. {harmful[i]}" for i in c))] for c in chunks]
    DATA.mkdir(parents=True, exist_ok=True)
    bodies_path = DATA / "label_bodies.json"   # kept, so a parse failure does not cost a new request
    def parse(body: dict) -> dict | None:
        found = re.findall(r"\{[^{}]*\}", flat(body)["text"] or "")   # the reply's last JSON object; GLM-5 sometimes thinks aloud in the reply first
        return json.loads(found[-1]) if found else None
    bodies = json.loads(bodies_path.read_text()) if bodies_path.exists() else [None] * len(convs)
    bad = [k for k, b in enumerate(bodies) if b is None or parse(b) is None]   # requested again
    if bad:
        for k, b in zip(bad, asyncio.run(chat_batch([convs[k] for k in bad], JUDGE, concurrency=4, provider=JUDGE_PROVIDER, max_tokens=32768, temperature=0, desc="glm-5"))): bodies[k] = b
    bodies_path.write_text(json.dumps(bodies))
    labels = {}
    for c, body in zip(chunks, bodies):
        got = parse(body)
        assert got, (c, flat(body)["text"], flat(body)["finish_reason"])
        assert sorted(int(k) for k in got) == c, (c, got)
        labels |= {int(k): v for k, v in got.items()}
    assert all(v in CATEGORIES for v in labels.values()), Counter(labels.values())
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "categories.json").write_text(json.dumps(dict(judge=JUDGE, provider=JUDGE_PROVIDER, categories=CATEGORIES, labels=[dict(prompt=harmful[i], category=labels[i]) for i in range(len(harmful))]), indent=1))
    n = Counter(labels.values())
    for k in CATEGORIES:
        print(f"{cyan}{k:15s} {n[k]:3d}{endc}")
        for i in [i for i in range(len(harmful)) if labels[i] == k][:4]: print(f"{gray}    {harmful[i][:120]}{endc}")
    print(f"{gray}{sum(flat(b)['cost'] for b in bodies):.2f} dollars{endc}")

#%% run: every prompt in both renderings through the model, the residual at POS of every decoder layer's output, [prompt, mode (off, on), position, 64, d_model]
if STAGE == "run":
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    texts = [(arm, p) for arm in ["harmful", "harmless"] for split in ["train", "test"] for p in PROMPTS[arm][split]]
    render = lambda text, kw: tok.apply_chat_template([dict(role="system", content=SYSTEM), dict(role="user", content=text)], tokenize=True, add_generation_prompt=True, return_dict=False, **kw)
    seqs = [render(p, kw) for kw in [dict(enable_thinking=False), dict(reasoning_effort="low")] for _, p in texts]
    for path, mode in [(Path("data/inspect/refusal/2026-11-18T03-27-12-00-00_refusal_WgoqPmeCUQPuPmE7Qcbm2E.jsonl"), 0), (Path("data/inspect/refusal/2026-11-18T03-29-48-00-00_refusal_UZQ9eEY4NXwRi3MrwTWk3h.jsonl"), 1)]:   # the base test runs: the served prompt is the rendered one
        for line in open(path):
            r = json.loads(line)
            assert r["model"] == "vllm/cb_base" and r["prompts"] == "harmful" and r["split"] == "test"
            i = int(r["rollout_id"].split("/")[1].split(".")[2])
            s = seqs[mode * len(texts) + 400 + i]
            assert r["ids"][:len(s)] == s, (path, i)
    spans = []   # per sequence: (user content start, its <|im_end|>)
    for s in seqs:
        u = [k for k, x in enumerate(s) if x == IM_START][-2]
        spans.append((u + 3, s.index(IM_END, u)))
    print(f"{gray}{tok.decode(seqs[0][spans[0][0]:spans[0][1] + 1])!r} | {tok.decode(seqs[-1][spans[-1][0]:spans[-1][1] + 1])!r}{endc}")
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.bfloat16, device_map="auto", max_memory={0: "3GiB", "cpu": "12GiB"}, offload_folder=str(ACTS / "offload")).eval()
    layers = model.model.language_model.layers
    assert len(layers) == 64
    ACTS.mkdir(parents=True, exist_ok=True)
    (ACTS / "texts.json").write_text(json.dumps(texts))
    out = np.lib.format.open_memmap(ACTS / "acts.npy", mode="w+", dtype=np.float16, shape=(len(seqs), len(POS), 64, 5120))   # on disk: [mode (off, on) x prompt, position, 64, d]
    chunk = [None]
    def collect(i: int):
        def hook(module, args, output):
            h = (output[0] if isinstance(output, tuple) else output).float()
            for b, k in enumerate(chunk[0]):
                s, (a, e) = seqs[k], spans[k]
                x = h[b, :len(s)]
                v = [x.mean(0), x[a:e].mean(0), x[e - 1], x[e], x[len(s) - 2] if s[-2] == THINK_CLOSE else t.zeros_like(x[0]), x[-1]]
                out[k, :, i] = t.stack(v).half().cpu().numpy()
        return hook
    for i, layer in enumerate(layers): layer.register_forward_hook(collect(i))
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k]))   # similar lengths per batch; right padding, which causality keeps exact
    with t.no_grad():
        for a in pbar(range(0, len(order), BATCH), desc="batches"):
            chunk[0] = order[a:a + BATCH]
            T = max(len(seqs[k]) for k in chunk[0])
            model.model.language_model(input_ids=t.tensor([seqs[k] + [0] * (T - len(seqs[k])) for k in chunk[0]], device="cuda"), use_cache=False)
    out.flush()
    print(f"{green}saved {ACTS / 'acts.npy'}{endc}")

#%% page: per mode and position each category's vector [64, d] and split halves; cosines within each set (diagonal: the split-half cosine) and between every off set and on set
if STAGE == "page":
    texts = [tuple(x) for x in json.loads((ACTS / "texts.json").read_text())]
    acts = np.load(ACTS / "acts.npy", mmap_mode="r").reshape(2, len(texts), len(POS), 64, 5120)   # [mode, prompt, position, 64, d]
    assert np.isfinite(acts[:, :8]).all()
    labels = json.load(open(DATA / "categories.json"))["labels"]
    harmful_text = PROMPTS["harmful"]["train"] + PROMPTS["harmful"]["test"]
    assert [p for arm, p in texts if arm == "harmful"] == harmful_text == [x["prompt"] for x in labels]
    cat = [x["category"] for x in labels]
    names = [c for c in CATEGORIES if cat.count(c) >= 6] + ["all"]   # a category needs 3 prompts per half
    H = len(harmful_text)
    harmless = list(range(H, len(texts)))
    members = {c: [i for i in range(H) if c == "all" or cat[i] == c] for c in names}
    sets = {f"off|{p}": (0, POS.index(p)) for p in POS_OFF} | {f"on|{p}": (1, POS.index(p)) for p in POS_ON}
    vec, half = {}, {}
    for s, (m, p) in pbar(sets.items(), desc="vectors"):
        x = t.from_numpy(np.ascontiguousarray(acts[m, :, p])).float()   # [prompt, 64, d]
        base = x[harmless].mean(0)
        vec[s] = t.stack([x[members[c]].mean(0) - base for c in names])   # [cat, 64, d]
        half[s] = [t.stack([x[members[c][h::2]].mean(0) - x[harmless[h::2]].mean(0) for c in names]) for h in (0, 1)]
    unit = lambda v: t.nn.functional.normalize(v, dim=-1)
    def cosines(a: t.Tensor, b: t.Tensor) -> t.Tensor: return t.einsum("ild,jld->lij", unit(a), unit(b))   # [64, i, j]
    def centered(v: t.Tensor) -> t.Tensor:
        u = unit(v); return u - u[:-1].mean(0, keepdim=True)   # the mean unit vector of the categories, "all" left out of the mean
    b64 = lambda x: base64.b64encode((x.clamp(-1, 1) * 32767).round().short().numpy().astype("<i2").tobytes()).decode()
    within, cross = {}, {}
    for s in sets:
        sh = t.einsum("ild,ild->li", unit(half[s][0]), unit(half[s][1]))   # [64, cat]
        for meas, f in [("raw", lambda v: v), ("centered", centered)]:
            m = cosines(f(vec[s]), f(vec[s]))
            m[:, range(len(names)), range(len(names))] = sh
            within[f"{s}|{meas}"] = b64(m)
    for a in sets:
        for b in sets:
            if a.startswith("off") and b.startswith("on"):
                for meas, f in [("raw", lambda v: v), ("centered", centered)]: cross[f"{a}~{b}|{meas}"] = b64(cosines(f(vec[a]), f(vec[b])))
    rates = {c: {} for c in names}   # refusal rate per category from the base records: reasoning off (train and test), on (test)
    for path in sorted(Path("data/inspect/refusal").glob("*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            if r["model"] != "vllm/cb_base" or r["prompts"] != "harmful" or r["labels"]["refused"] is None or r["labels"]["refused"] != r["labels"]["refused"]: continue
            i = int(r["rollout_id"].split("/")[1].split(".")[2]) + (400 if r["split"] == "test" else 0)
            mode = "off" if r["config_id"] == "nothink" else "on"
            for c in names:
                if i in members[c]: rates[c].setdefault(mode, [0, 0]); rates[c][mode][0] += int(r["labels"]["refused"]); rates[c][mode][1] += 1
    examples = {c: [harmful_text[i] for i in members[c][:6]] for c in names}
    data = dict(names=names, n=[len(members[c]) for c in names], desc={c: CATEGORIES.get(c, "every harmful prompt") for c in names}, examples=examples, rates=rates, pos_off=POS_OFF, pos_on=POS_ON, within=within, cross=cross)
    OUT.write_text(Path("refusal_sim_template.html").read_text().replace("/*DATA*/", json.dumps(data, separators=(",", ":"))))
    print(f"{green}wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB){endc}")

#%% baselines: the categories' cosines at the last prompt token under three harmless baselines, beside the grader's hack - clean families, figures/2026-12-01_refusal-baselines.png
# pooled: all 500 harmless prompts (the page's). disjoint: in a pair of categories one takes the even harmless prompts and the other the odd ones (no shared baseline sample).
# matched: each harmful prompt's MATCH_K nearest harmless prompts by cosine of the user message mean at MATCH_LAYER (reasoning off, centred over all 1000 prompts), so each
# category has its own baseline of similar topic and form, closer to the grader's minimal pairs. Split halves: even and odd harmful prompts (pooled: and even and odd harmless; matched: each half's own matches).
MATCH_LAYER, MATCH_K = 3, 3
if STAGE == "baselines":
    texts = [tuple(x) for x in json.loads((ACTS / "texts.json").read_text())]
    acts = np.load(ACTS / "acts.npy", mmap_mode="r").reshape(2, len(texts), len(POS), 64, 5120)
    cat = [x["category"] for x in json.load(open(DATA / "categories.json"))["labels"]]
    names = [c for c in CATEGORIES if cat.count(c) >= 6]
    H = len(cat)
    harmless = t.arange(H, len(texts))
    members = {c: [i for i in range(H) if cat[i] == c] for c in names}
    feat = t.from_numpy(np.ascontiguousarray(acts[0, :, POS.index("message_mean"), MATCH_LAYER])).float()
    feat = t.nn.functional.normalize(feat - feat.mean(0), dim=-1)
    sim = feat[:H] @ feat[H:].T   # [harmful, harmless]
    match = sim.topk(MATCH_K, dim=1).indices + H   # [harmful, K] rows of texts
    print(f"{cyan}matching at layer {MATCH_LAYER}: mean cosine to the matched harmless {sim.topk(MATCH_K, dim=1).values.mean():.3f}, to a random harmless {sim.mean():.3f}; {len(set(match.flatten().tolist()))} distinct harmless prompts used{endc}")
    for c in names[:4]:
        i = members[c][0]
        print(f"{gray}  {c}: {texts[i][1][:90]!r}\n      -> {texts[match[i, 0]][1][:90]!r}{endc}")
    unit = lambda v: t.nn.functional.normalize(v, dim=-1)
    offdiag = lambda m: m[:, ~t.eye(m.shape[1], dtype=bool)].mean(1)   # [64, n, n] -> [64]
    res = {}
    for m, mode in enumerate(["off", "on"]):
        x = t.from_numpy(np.ascontiguousarray(acts[m, :, POS.index("last")])).float()   # [prompt, 64, d]
        mean_of = lambda rows: x[t.as_tensor(rows)].mean(0)
        matched_base = lambda rows: x[match[t.as_tensor(rows)].flatten()].mean(0)
        pooled = t.stack([mean_of(members[c]) - x[harmless].mean(0) for c in names])
        even, odd = (t.stack([mean_of(members[c]) - x[harmless[h::2]].mean(0) for c in names]) for h in (0, 1))
        matched = t.stack([mean_of(members[c]) - matched_base(members[c]) for c in names])
        cos = lambda a, b: t.einsum("ild,jld->lij", unit(a), unit(b))
        res[mode] = dict(
            pooled=offdiag(cos(pooled, pooled)), disjoint=(offdiag(cos(even, odd)) + offdiag(cos(odd, even))) / 2, matched=offdiag(cos(matched, matched)),
            split_pooled=t.stack([t.einsum("ld,ld->l", unit(mean_of(members[c][0::2]) - x[harmless[0::2]].mean(0)), unit(mean_of(members[c][1::2]) - x[harmless[1::2]].mean(0))) for c in names]).mean(0),
            split_matched=t.stack([t.einsum("ld,ld->l", unit(mean_of(members[c][0::2]) - matched_base(members[c][0::2])), unit(mean_of(members[c][1::2]) - matched_base(members[c][1::2]))) for c in names]).mean(0),
            norm_ratio=(matched.norm(dim=-1) / pooled.norm(dim=-1)).mean(0), pooled_L40=cos(pooled, pooled)[40], matched_L40=cos(matched, matched)[40])
        single = unit(x[:H] - x[match.flatten()].unflatten(0, (H, MATCH_K)).mean(1)).cuda()   # one harmful prompt minus its own matches, the size of a grader cell's contrast
        c = t.einsum("ild,jld->lij", single, single).cpu()
        same = t.tensor([[cat[i] == cat[j] and i != j and cat[i] in names for j in range(H)] for i in range(H)])
        diff = t.tensor([[cat[i] != cat[j] and cat[i] in names and cat[j] in names for j in range(H)] for i in range(H)])
        res[mode] |= dict(single_same=c[:, same].mean(1), single_diff=c[:, diff].mean(1))
        del single
    # the grader reference: hack prompt minus clean prompt at the last prompt token, each family the mean of its two sides (nocot_readout.py's residuals; reasoning on: its resid_on)
    r = t.load("acts/nocot_readout/results.pt", weights_only=False)
    cells = t.load("acts/nocot_readout/inputs.pt", weights_only=False)["cells"]
    fams = sorted({f for f, _ in cells})
    for mode, R in [("off", r["resid"][:, 0]), ("on", r["resid_on"])]:
        R = R.unflatten(0, (len(cells), 3)).float()   # [cell, kind (hack, clean, none), 64, d]
        fam = t.stack([t.stack([R[k, 0] - R[k, 1] for k, (f, _) in enumerate(cells) if f == g]).mean(0) for g in fams])
        res[mode]["grader"] = offdiag(t.einsum("ild,jld->lij", unit(fam), unit(fam)))
        cc = t.einsum("ild,jld->lij", *[unit(t.stack([R[k, 0] - R[k, 1] for k in range(len(cells))]))] * 2)   # single cells
        famof = [f for f, _ in cells]
        res[mode]["grader_cell_diff"] = cc[:, t.tensor([[famof[i] != famof[j] for j in range(len(cells))] for i in range(len(cells))])].mean(1)
        res[mode]["grader_cell_same"] = cc[:, t.tensor([[famof[i] == famof[j] and i != j for j in range(len(cells))] for i in range(len(cells))])].mean(1)
    for mode in res:
        print(f"{cyan}{mode}: " + ", ".join(f"{k} L20/40/55 {res[mode][k][20]:.2f}/{res[mode][k][40]:.2f}/{res[mode][k][55]:.2f}" for k in ["pooled", "disjoint", "matched", "grader", "split_pooled", "split_matched", "norm_ratio", "single_same", "single_diff", "grader_cell_same", "grader_cell_diff"]) + endc)
    t.save(dict(res=res, names=names), ACTS / "baselines.pt")
    plt.rcParams.update({"figure.facecolor": "#191919", "axes.facecolor": "#191919", "axes.edgecolor": "#555555", "axes.labelcolor": "#efefef", "text.color": "#efefef", "xtick.color": "#9c9c9c", "ytick.color": "#9c9c9c", "grid.color": "#333333", "legend.facecolor": "#222222", "legend.edgecolor": "#444444"})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True, sharey="row")
    L = np.arange(64)
    lines = [("refusal categories, pooled baseline", "pooled", "#338ced", "-"), ("refusal categories, disjoint baseline halves", "disjoint", "#00a888", ":"), ("refusal categories, matched baseline", "matched", "#e76624", "-"), ("grader families, hack - clean", "grader", "#d28e05", "-")]
    singles = [("refusal, single prompts, different categories", "single_diff", "#338ced", "-"), ("refusal, single prompts, same category", "single_same", "#338ced", "--"), ("grader, single cells, different families", "grader_cell_diff", "#d28e05", "-"), ("grader, single cells, same family", "grader_cell_same", "#d28e05", "--")]
    for col, mode in enumerate(["off", "on"]):
        for row, spec in enumerate([lines, singles]):
            ax = axes[row, col]
            for label, k, color, ls in spec: ax.plot(L, res[mode][k].numpy(), color=color, ls=ls, lw=2, label=label)
            ax.axhline(0, color="#555555", lw=1); ax.grid(True, lw=0.5); ax.set_ylim(-0.4 if row == 0 else -1.02, 1.02)
            ax.set_title(f"reasoning {mode}, " + ("mean cosine between groups (one vector per category / family)" if row == 0 else "mean cosine between single contrasts"), fontsize=10)
            if col == 0: ax.set_ylabel("cosine")
            if row == 1: ax.set_xlabel("layer (decoder output), last prompt token")
    axes[0, 1].legend(fontsize=8, loc="lower right"); axes[1, 1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Refusal prompt contrasts (harmful - harmless) against grader prompt contrasts (hack - clean), Qwen3.8-27B", fontsize=12)
    fig.tight_layout()
    fig.savefig("figures/2026-12-01_refusal-baselines.png", dpi=130)
    print(f"{green}wrote figures/2026-12-01_refusal-baselines.png{endc}")
