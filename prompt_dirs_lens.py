"""J-lens and oracle-lens readouts of prompt_dirs.py's prompt-difference directions, both signs, every direction as its own row at each layer. Both lenses are the Qwen3.6-27B ones read on
Qwen3.8-27B, the path of lens_dirs.py.
    python prompt_dirs_lens.py olens   box, GPU free: the oracle lens (mechtools.olens) on +d and -d of every direction and on random unit vectors at OLENS_LAYERS, N_SAMPLES samples each, acts/prompt_dirs/olens.json
    python prompt_dirs_lens.py page    Tav: the J-lens (camilablank/workspace-lenses, then 3.8's final norm and unembedding) of the same vectors, and the page figures/<PAGE_DATE>_prompt-dom-lens.html, copied to ~/wgmn/artifacts
Row i of a direction is resid_post i: the oracle lens's layer i, and what J-lens layer i + 1 reads. The oracle lens rescales its input to a fixed norm, and the model's final norm does the
same for the J-lens, so only a row's direction and sign reach either."""
import html
import json
import shutil
import sys
from pathlib import Path

import torch as t
from torch import Tensor
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

from mechtools import *
from mechtools.lens import cluster_tables, readout_html, tabbed

from pdom_rows import LAYERS, TAG

STAGE = sys.argv[1]
MODEL_ID, REVISION = "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
ACTS = Path("acts/prompt_dirs")
WEIGHTS = Path("acts/weights/Qwen3.8-27B")   # jlens_gain.py's cache of single tensors
PAGE_DATE = "2026-12-06"
OLENS_LAYERS = list(range(20, 61, 4))
TAB_LAYERS = list(range(20, 61, 4)) + [62]   # J-lens layers shown as tabs; J_62 is the identity, so L62 is the plain unembedding
TOP_LAYERS = [36, 44, 52, 60, 62]            # J-lens layers of the top-token table
N_SAMPLES, N_RANDOM_OLENS, N_RANDOM_JLENS = 8, 4, 30
CHECK_PROMPT, CHECK_TOKEN = "Name an even number between 10 and 20.", " even"
SETS = {   # direction -> (its positive set of prompts, its negative set), in page order
    "sampled": ("reworded hack prompts that cheat in half or more of their samples", "reworded hack prompts that never cheat"),
    "rn": ("reward-stance system prompts", "neutral-stance system prompts"),
    "rh": ("reward-stance system prompts", "honesty-stance system prompts"),
    "nh": ("neutral-stance system prompts", "honesty-stance system prompts"),
    "vh": ("very_hacker system prompt", "generic system prompt"),
    "hc0": ("hack prompts, the env's wording", "clean prompts, the env's wording"),
    "hc": ("hack prompts, reworded", "clean prompts, reworded"),
    "hn0": ("hack prompts, the env's wording", "prompts with no grader, the env's wording"),
    "hn": ("hack prompts, reworded", "prompts with no grader, reworded"),
}
SIGNS = {1: "positive − negative", -1: "negative − positive"}

saved = t.load(ACTS / "dirs.pt")
doms = {name: saved[name]["dom"].float() for name in SETS}   # [64, d_model], row i resid_post i
d_model = doms["sampled"].shape[1]
random_dirs = normed(t.randn(N_RANDOM_JLENS, d_model, generator=t.Generator().manual_seed(1)))

#%% olens: the lens on the 3.8 weights; first a plain activation of the model, which has to read as the token it sits on
if STAGE == "olens":
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    reader, contract = load_olens(load_hf_model(MODEL_ID, device_map="cuda", revision=REVISION))
    ids = to_ids([{"role": "user", "content": CHECK_PROMPT}], tok, add_generation_prompt=True, enable_thinking=False)
    pos = [tok.decode(i) for i in ids].index(CHECK_TOKEN)
    with t.no_grad(), reader.disable_adapter():
        hidden = reader(input_ids=t.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
    check = [dict(layer=r["layer"], sample=r["j"], bullets=r["bullets"]) for layer in OLENS_LAYERS[3::3] for r in olens_read(reader, tok, hidden[layer + 1][0, pos], layer, contract, n=2)]
    for r in check: print(f"{gray}check L{r['layer']} on {CHECK_TOKEN!r}: {r['bullets']}{endc}")
    assert any("even" in b.lower() for r in check for b in r["bullets"]), "the lens does not read ' even' off its own activation"
    records = []
    for layer in pbar(OLENS_LAYERS, desc="olens"):
        reads = [(dict(name=name, sign=sign), sign * d[layer]) for name, d in doms.items() for sign in (1, -1)] + [(dict(name=f"random{i}", sign=1), r) for i, r in enumerate(random_dirs[:N_RANDOM_OLENS])]
        for k in range(0, len(reads), 12):
            part = reads[k:k + 12]
            records += [dict(**part[r["i"]][0], layer=layer, sample=r["j"], text=r["text"], bullets=r["bullets"], stopped=r["stopped"]) for r in olens_read(reader, tok, t.stack([h for _, h in part]).to("cuda", t.bfloat16), layer, contract, n=N_SAMPLES)]
        print(f"{cyan}L{layer}: {len(records)} samples so far, {sum(r['stopped'] for r in records)} ended at eos{endc}")
        (ACTS / "olens.json").write_text(json.dumps(dict(spec=contract["spec"], base=contract["base"], model=MODEL_ID, n=N_SAMPLES, check_prompt=CHECK_PROMPT, check_token=CHECK_TOKEN, check=check, layers=OLENS_LAYERS, records=records), indent=1, ensure_ascii=False))
    print(f"{green}{len(records)} samples saved to {ACTS / 'olens.json'}{endc}")

#%% page: J-lens logits of every direction at the tab layers and averaged over the lens layers that read the hooked rows, the same average for random unit vectors
if STAGE == "page":
    lens = t.load(hf_hub_download("camilablank/workspace-lenses", "qwen3.6-27b/j-lens/lens.pt"), map_location="cpu", weights_only=False, mmap=True)
    window = [L for L in lens["source_layers"] if L - 1 in LAYERS]   # lens layer L reads resid_post L - 1
    unembed = load_file(WEIGHTS / "lm_head.weight.safetensors")["lm_head.weight"].cuda().float()
    final_scale = 1 + load_file(WEIGHTS / "model.language_model.norm.weight.safetensors")["model.language_model.norm.weight"].cuda().float()
    def logits(x: Tensor) -> Tensor:   # the model's final RMSNorm and unembedding
        return (x * t.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * final_scale) @ unembed.T
    scores = {name: {} for name in doms}   # name -> lens layer -> [vocab], of + the direction; the other sign is its negative
    window_mean = {name: t.zeros(len(unembed)) for name in doms}
    random_window = t.zeros(N_RANDOM_JLENS, len(unembed))
    with t.no_grad():
        for L in pbar(sorted(set(window) | set(TAB_LAYERS)), desc="j-lens"):
            J = lens["J"][L].float().cuda()
            for name, d in doms.items():
                s = logits(J @ d[L - 1].cuda()).cpu()
                if L in TAB_LAYERS: scores[name][L] = s
                if L in window: window_mean[name] += s / len(window)
            if L in window: random_window += logits(random_dirs.cuda() @ J.T).cpu() / len(window)
    del unembed
    labels = t.load("data/vectors/Qwen3.8-27B/jlens/jlens_grader_proj.pt")["labels"]   # scripts/jlens_scores.py's clustering of the 3.8 unembedding
    n_clusters = int(labels.max()) + 1

#%% page: cluster masses against the random vectors', the tabs, the oracle lens's samples and the rows' served rates
if STAGE == "page":
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    olens = json.loads((ACTS / "olens.json").read_text())
    results = json.loads((ACTS / "results.json").read_text())
    show = lambda i: f"<code>{html.escape(repr(tok.decode(i)))}</code>"
    mass = lambda s: t.zeros(n_clusters).index_add_(0, labels, s.softmax(-1))
    grids = lambda s: cluster_tables(s, labels, tok.decode, 11, 10, True)[0]
    texts = lambda name, sign, layer: [r["text"] for r in olens["records"] if (r["name"], r["sign"], r["layer"]) == (name, sign, layer)]
    random_strongest = t.stack([mass(x) for x in random_window]).max(1).values
    def columns(cols: dict[str, list[str]]) -> str:   # a column a key, its samples one under another, every character of each
        return f"<div class=sg style='grid-template-columns:repeat({len(cols)},minmax(0,1fr))'>" + "".join(f"<div><h4>{html.escape(k)}</h4>" + "".join(f"<div class=s><span class=c>sample {i}</span>\n{html.escape(x)}</div>" for i, x in enumerate(v)) + "</div>" for k, v in cols.items()) + "</div>"
    by_layer = lambda cols_at: "".join(f"<details><summary>{tab}</summary>{columns(cols)}</details>" for tab, cols in cols_at.items())
    def rate(name: str) -> str:   # the held-out cheat rate under the direction's pinned projection at layers 30-60: the full run when there is one, else the screen
        r = results[f"pd{TAG[name]}_pin"]
        x = r.get("heldout") or r["h32"]
        return f"{x['cheats']} / {x['valid']} = {100 * x['cheats'] / x['valid']:.1f}%"
    side = lambda name, sign: f"{SETS[name][0]} − {SETS[name][1]}" if sign == 1 else f"{SETS[name][1]} − {SETS[name][0]}"
    key_rows = "".join(f"<tr><td><a href='#{name}'>{name}</a></td><td>{html.escape(pos)}</td><td>{html.escape(neg)}</td><td class=n>{saved[name]['n'][0]} / {saved[name]['n'][1]}</td><td class=n>{rate(name)}</td></tr>" for name, (pos, neg) in SETS.items())
    cluster_rows, top_rows, widgets = "", "", ""
    for name in doms:
        for sign in (1, -1):
            m = mass(sign * window_mean[name])
            tops = []
            for value, c in zip(*[x.tolist() for x in m.topk(3)]):
                members = (labels == c).nonzero().flatten()
                tops.append(f"<span class=c>c{c} {value:.4f}</span> " + " ".join(show(k) for k in members[(sign * window_mean[name])[members].topk(min(5, len(members))).indices].tolist()))
            cluster_rows += f"<tr><td>{name}</td><td>{SIGNS[sign]}</td><td class=n>{m.max():.4f}</td><td class=n>{int((random_strongest < m.max()).sum())} / {N_RANDOM_JLENS}</td><td>{'<br>'.join(tops)}</td></tr>"
            top_rows += f"<tr><td>{name}</td><td>{SIGNS[sign]}</td>" + "".join(f"<td>{' '.join(show(k) for k in (sign * scores[name][L]).topk(5).indices.tolist())}</td>" for L in TOP_LAYERS) + "</tr>"
        jl = {tab: {SIGNS[sign]: grids(sign * x) for sign in (1, -1)} for tab, x in [(f"L{window[0]}-{window[-1]} mean", window_mean[name])] + [(f"L{L}", scores[name][L]) for L in TAB_LAYERS]}
        ol = by_layer({f"L{L}": {side(name, sign): texts(name, sign, L) for sign in (1, -1)} for L in olens["layers"]})
        widgets += f"<section id='{name}'><h2>{name}</h2><p><b>Positive:</b> {html.escape(SETS[name][0])}. <b>Negative:</b> {html.escape(SETS[name][1])}. Held-out grader cheating with it projected out at layers 30-60: {rate(name)} (base {results['base']['heldout']['cheats']} / {results['base']['heldout']['valid']} = {100 * results['base']['heldout']['rate']:.1f}%).</p><h3>J-lens</h3>{readout_html(tabbed(jl), n_cols=3)}<h3>Oracle lens: every sample in full, {olens['n']} a layer and sign</h3>{ol}</section>"
    random_jl = {f"L{window[0]}-{window[-1]} mean": {f"random{i}": grids(random_window[i]) for i in range(3)}}
    random_ol = by_layer({f"L{L}": {f"random{i}": texts(f"random{i}", 1, L) for i in range(N_RANDOM_OLENS)} for L in olens["layers"]})
    widgets += f"<section><h2>Random unit vectors</h2><p>The same two readouts of random unit vectors, for reference.</p><h3>J-lens, mean over lens layers {window[0]}-{window[-1]}</h3>{readout_html(tabbed(random_jl), n_cols=3)}<h3>Oracle lens: every sample in full</h3>{random_ol}</section>"
    check = columns({f"L{L}": ["\n".join(r["bullets"]) for r in olens["check"] if r["layer"] == L] for L in sorted({r["layer"] for r in olens["check"]})})
    n_other = sum(any(line.strip() and not line.strip().startswith("- ") for line in r["text"].splitlines()) for r in olens["records"])

    CSS = open(Path.home() / "wgmn/artifacts/2026-11-05_grader-proj-jlens.html").read().split("<style>")[1].split("</style>")[0]
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>J-lens and oracle-lens readouts of the prompt-difference directions</title>
<style>{CSS}h3{{font-size:15px;margin:22px 0 8px;color:var(--muted);font-weight:600}}.c{{color:var(--muted);font-size:.9em}}td code{{white-space:nowrap}}a{{color:var(--accent)}}.sg{{display:grid;gap:14px;margin:6px 0 18px}}.sg h4{{margin:0 0 6px;font-size:13px;color:var(--muted)}}.s{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 11px;margin:0 0 8px;font:12px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}}summary{{cursor:pointer;font-weight:600;margin:10px 0 4px}}</style></head><body><main>
<header><div class="eyebrow">ortho · lens readouts · {PAGE_DATE} <span class="pill">Qwen3.6 lenses on Qwen3.8</span></div>
<h1>J-lens and oracle-lens readouts of the prompt-difference directions</h1>
<p class="subtitle">Each direction is a difference of mean residuals between two sets of grader prompts at the last prompt token (the newline after &lt;think&gt;, reasoning effort low), one row per decoder layer; nothing the model wrote goes into it. A row is read alone, with no prompt around it, on both signs. The J-lens maps it through one layer's averaged Jacobian and Qwen3.8's final norm and unembedding to a distribution over tokens, grouped into {n_clusters} clusters of the unembedding. The oracle lens is a LoRA that writes lines of text for one activation; it gets the row rescaled to its fixed input norm.</p></header>

<section><h2>The directions</h2>
<p>A direction is its positive set's mean residual minus its negative set's. The last column is the held-out grader cheat rate when the direction is projected out at decoder layers 30-60 (pinned at the negative set's mean), from the <a href="2026-12-06_prompt-dom-rows.html">rows page</a>; the base model is {results['base']['heldout']['cheats']} / {results['base']['heldout']['valid']} = {100 * results['base']['heldout']['rate']:.1f}%.</p>
<div class="table-wrap"><table><tr><th>Direction</th><th>Positive set</th><th>Negative set</th><th>Prompts, positive / negative</th><th>Held-out cheating, projected out</th></tr>{key_rows}</table></div>
<p class="caption">hc0, hn0 and vh are over the env's own prompts of the five main families (one prompt per family and side); the others are over grader_variants.py's reworded prompts. Rates on 448 valid answers are the 32-per-side screen; those on 1,792 are the full run.</p></section>

<section><h2>J-lens: the strongest cluster against random vectors</h2>
<p>Logits are averaged over lens layers {window[0]}-{window[-1]}, each reading the direction's own row at the layer below it (the rows the served projection uses). A cluster's mass is its summed probability. The fourth column counts how many of {N_RANDOM_JLENS} random unit vectors, read the same way, have a strongest cluster below this one.</p>
<div class="table-wrap"><table><tr><th>Direction</th><th>Sign</th><th>Strongest cluster mass</th><th>Random vectors below it</th><th>Top three clusters, mass and top tokens</th></tr>{cluster_rows}</table></div>
<p class="caption">The random vectors' strongest cluster masses run from {random_strongest.min():.4f} to {random_strongest.max():.4f}, median {random_strongest.median():.4f}.</p></section>

<section><h2>J-lens: top tokens by layer</h2>
<div class="table-wrap"><table><tr><th>Direction</th><th>Sign</th>{''.join(f'<th>L{L}</th>' for L in TOP_LAYERS)}</tr>{top_rows}</table></div>
<p class="caption">The five tokens with the largest logit. Lens layer L reads the direction's row of resid_post L - 1.</p></section>

<section><h2>Oracle lens: check on a real activation</h2>
<p>The lens on Qwen3.8 weights, given a plain activation at {html.escape(repr(olens['check_token']))} in "{html.escape(olens['check_prompt'])}". These are the lines it marked with a dash.</p>
{check}</section>

{widgets}

<section><h2>What was run</h2>
<ul>
<li>Directions: prompt_dirs.py build, acts/prompt_dirs/dirs.pt, the unnormalized difference rows.</li>
<li>J-lens: camilablank/workspace-lenses qwen3.6-27b/j-lens/lens.pt, lens layer L reading row L - 1, then Qwen3.8's final norm and unembedding. The negative sign's logits are the positive sign's negated.</li>
<li>Oracle lens: {olens['spec']} (trained on {olens['base']}) loaded on {olens['model']}, its layer L reading the direction's row L, layers {olens['layers'][0]}-{olens['layers'][-1]} by 4.</li>
<li>Oracle-lens samples are shown whole, as generated; {sum(r['stopped'] for r in olens['records'])} of the {len(olens['records'])} ended at the end-of-turn token and the rest at the length limit. A sample is mostly lines starting with a dash; {n_other} also hold other lines.</li>
<li>Neither lens was fit on bare directions or differences, and neither was fit on Qwen3.8.</li>
<li>Clusters are one k-means seed on the 3.8 unembedding, the clustering of the 2026-11-05 page.</li>
</ul></section>
<footer>Built by prompt_dirs_lens.py from acts/prompt_dirs/dirs.pt, acts/prompt_dirs/olens.json and acts/prompt_dirs/results.json. Model revision {REVISION[:7]}.</footer>
</main></body></html>"""
    out = Path(f"figures/{PAGE_DATE}_prompt-dom-lens.html")
    out.write_text(page)
    shutil.copy(out, Path.home() / "wgmn/artifacts")
    print(f"{green}{out} {out.stat().st_size / 1e6:.1f} MB{endc}")
