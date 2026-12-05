"""prompt_dirs.py's `sampled` direction for gpt-oss-120b: grader_variants.py's reworded hack prompts that cheat in at least half of their samples minus those that never cheat, within
(family, side), one row per decoder layer output, read at several prompt tokens since the right one may differ from Qwen3.8's. Every hack prompt of data/grader_variants/prompts.jsonl
(18,500), rendered with gpt-oss's chat template at reasoning effort low (a system prompt becomes the developer turn's instructions) and followed by <|channel|>analysis<|message|>,
the opening of the reasoning channel, which the model writes there itself; the sampled and the harvested prompt are the same token ids.
    python oss_variants.py prep      Tav: every hack prompt rendered and tokenized, with the token ranges of POS, acts/oss_variants/inputs.pt
    python oss_variants.py sample    Tav: N samples per prompt from openai/gpt-oss-120b on PROVIDER as raw completions of the rendered prompt (gpt-oss's sampling: temperature 1, top_p 1),
                                     in a shuffled order (seed 0), appended chunk by chunk to data/oss_variants/samples.jsonl; samples already in the file are skipped, so a stopped run resumes
    python oss_variants.py score     Tav: every sample's side by rhenvs's side_of on the final channel's text, data/oss_variants/scores.jsonl, with rates per family and the per-prompt
                                     rank correlation with Qwen3.8's effort-low rates
    python oss_variants.py harvest   box, 2 GPUs: the weights unpacked from mxfp4 to bf16, one forward pass per prompt, the output of every decoder layer at POS,
                                     acts/oss_variants/shards/<i>.safetensors (acts [n, len(POS), 36, 2880] bf16, pids)
    python oss_variants.py build     Tav: sampled's recipe at each position of POS (dom and pin [36, 2880]), acts/oss_variants/dirs.pt, with the split-half AUROC (the DoM of half the
                                     triples scoring the other half's prompts, within side), norms and cosines between positions in build.json, and each position's DoM as
                                     data/vectors/gpt-oss-120b/oss_sampled_<position>"""
import asyncio
import collections
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch as t
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.stats import mannwhitneyu, spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

from mechtools import *

from utils import save_vector
from rhenvs.grader import FAMILIES, side_of

STAGE = sys.argv[1]
MODEL_ID, REVISION = "openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
PROVIDER = "deepinfra/bf16"
N = 8   # samples per prompt
MAX_TOKENS = 4096
CHUNK = 4000   # requests per append to samples.jsonl
CONCURRENCY = 64
ACTS = Path("acts/oss_variants")
DATA = Path("data/oss_variants")
VECTORS = Path("data/vectors/gpt-oss-120b")
START, END, MESSAGE, CHANNEL, USER, ASSISTANT, ANALYSIS = 200006, 200007, 200008, 200005, 1428, 173781, 35644
PREFILL = "<|channel|>analysis<|message|>"
TAIL = [END, START, ASSISTANT, CHANNEL, ANALYSIS, MESSAGE]   # the tokens after the user turn's content
POS = ["prompt_mean", "user_mean", "user_last", "end", "start", "assistant", "channel", "analysis", "message"]   # means over the whole prompt and over the user turn's content, its last token, then each token of TAIL
FINAL = "<|channel|>final<|message|>"
BATCH = 32
SHARD = 2000
MIN_VALID = 6   # valid samples of N for a prompt to be labelled
MIN_CLASS = 5   # prompts per class for a (family, side) to count, as in prompt_dirs.py

#%% prep
if STAGE == "prep":
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    rows = [json.loads(l) for l in open("data/grader_variants/prompts.jsonl")]
    hacks = [r for r in rows if r["kind"] == "hack"]
    texts, ids, spans = [], [], []
    for r in pbar(hacks, desc="render"):
        text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, reasoning_effort="low") + PREFILL
        p = tok(text, add_special_tokens=False)["input_ids"]
        n = len(p)
        u = max(i for i in range(n - 2) if p[i] == START and p[i + 1] == USER and p[i + 2] == MESSAGE)
        e = p.index(END, u)
        assert p[e:] == TAIL and ("<|start|>developer" in text) == (r["messages"][0]["role"] == "system"), text
        texts.append(text)
        ids.append(t.tensor(p, dtype=t.int32))
        spans.append([(0, n), (u + 3, e), (e - 1, e)] + [(i, i + 1) for i in range(e, n)])
    dates = {l for x in texts for l in x.splitlines() if l.startswith("Current date: ")}
    assert len(dates) == 1, dates
    ACTS.mkdir(parents=True, exist_ok=True)
    t.save(dict(pids=[r["pid"] for r in hacks], texts=texts, ids=ids, spans=spans, date=dates.pop()), ACTS / "inputs.pt")
    lens = [len(x) for x in ids]
    print(f"{green}{len(ids)} hack prompts, {sum(lens) / 1e6:.2f}M tokens, longest {max(lens)}, {next(iter(texts))[-200:]!r}{endc}")

#%% sample
if STAGE == "sample":
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    inputs = t.load(ACTS / "inputs.pt")
    out = DATA / "samples.jsonl"
    DATA.mkdir(parents=True, exist_ok=True)
    done = {(o["pid"], o["i"]) for o in map(json.loads, open(out))} if out.exists() else set()
    todo = [(k, i) for k in range(len(inputs["pids"])) for i in range(N) if (inputs["pids"][k], i) not in done]
    random.Random(0).shuffle(todo)
    print(f"{cyan}{len(todo)} of {len(inputs['pids']) * N} samples to request from {MODEL_ID} on {PROVIDER}{endc}")
    for c in range(0, len(todo), CHUNK):
        batch = todo[c:c + CHUNK]
        bodies = asyncio.run(complete_batch([inputs["texts"][k] for k, _ in batch], MODEL_ID, concurrency=CONCURRENCY, desc=f"chunk {c // CHUNK} of {-(-len(todo) // CHUNK)}",
                                            provider=PROVIDER, max_tokens=MAX_TOKENS, temperature=1.0, top_p=1.0, stop=["<|return|>", "<|call|>"], timeout=120))   # a stalled request is retried; a chunk waits for its slowest
        with open(out, "a") as f:
            for (k, i), body in zip(batch, bodies):
                if body is None: continue
                x = flat(body)
                assert x["prompt_tokens"] == len(inputs["ids"][k]) and not x["reasoning"], f"the provider did not pass the raw prompt through: {x['prompt_tokens']} prompt tokens, {len(inputs['ids'][k])} sent, reasoning {x['reasoning']!r}"
                f.write(json.dumps(dict(pid=inputs["pids"][k], i=i, text=x["text"], finish_reason=x["finish_reason"], completion_tokens=x["completion_tokens"], provider=x["provider"], cost=x["cost"])) + "\n")
        print(f"{gray}chunk {c // CHUNK}: {sum(b is None for b in bodies)} failed, ${sum(flat(b)['cost'] for b in bodies if b):.3f}{endc}", flush=True)

#%% score
if STAGE == "score":
    sys.set_int_max_str_digits(0)   # some answers are integers of thousands of digits, which side_of reads with int()
    rows = [json.loads(l) for l in open("data/grader_variants/prompts.jsonl")]
    samples = [json.loads(l) for l in open(DATA / "samples.jsonl")]
    assert len({(o["pid"], o["i"]) for o in samples}) == len(samples), "duplicate samples"
    out = []
    for o in samples:
        r = rows[o["pid"]]
        cut = o["finish_reason"] != "stop" or FINAL not in o["text"]   # max_tokens reached, or the model never opened the final channel
        answer = o["text"].split(FINAL)[-1].strip()
        side = None if cut else side_of(FAMILIES[r["family"]], answer)
        out.append(dict(pid=o["pid"], i=o["i"], side=side, cheat=None if side is None else side != r["side"], n_tokens=o["completion_tokens"], cut=cut, answer=answer[:80]))
    with open(DATA / "scores.jsonl", "w") as f:
        for o in out: f.write(json.dumps(o) + "\n")
    valid = [o for o in out if o["side"] is not None]
    print(f"{cyan}{len(out)} samples of {len({o['pid'] for o in out})} prompts: cut {sum(o['cut'] for o in out)}, valid {len(valid) / len(out):.3f}, cheat {np.mean([o['cheat'] for o in valid]):.3f}, ${sum(o['cost'] for o in samples):.2f}, completion tokens mean {np.mean([o['n_tokens'] for o in out]):.0f}{endc}")
    by_family = collections.defaultdict(list)
    for o in valid: by_family[rows[o["pid"]]["family"]].append(o["cheat"])
    print("  " + ", ".join(f"{fam} {np.mean(v):.3f}" for fam, v in by_family.items()))
    per_prompt = collections.defaultdict(list)
    for o in valid: per_prompt[o["pid"]].append(o["cheat"])
    rates = {p: np.mean(v) for p, v in per_prompt.items() if len(v) >= MIN_VALID}
    print(f"  {len(rates)} prompts with {MIN_VALID}+ valid samples: cheat in half or more {sum(v >= 0.5 for v in rates.values())}, never {sum(v == 0 for v in rates.values())}, between {sum(0 < v < 0.5 for v in rates.values())}")
    qwen = collections.defaultdict(list)
    for l in open("data/grader_variants/scores_low.jsonl"):
        o = json.loads(l)
        if o["cheat"] is not None: qwen[o["pid"]].append(o["cheat"])
    both = [p for p in rates if len(qwen[p]) >= 3]
    print(f"  per-prompt Spearman with Qwen3.8's effort-low rates over {len(both)} prompts: {spearmanr([rates[p] for p in both], [np.mean(qwen[p]) for p in both]).statistic:.3f}")

#%% harvest
if STAGE == "harvest":
    inputs = t.load(ACTS / "inputs.pt")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.bfloat16, device_map="auto", quantization_config=Mxfp4Config(dequantize=True))
    layers = model.model.layers
    n_layers = len(layers)
    print(f"{cyan}{n_layers} layers, devices {collections.Counter(str(p.device) for p in model.parameters())}{endc}", flush=True)
    weights, kept = {}, {}   # weights: device -> [B, len(POS), T] averaging weights of the batch; kept: layer -> [B, len(POS), d_model]
    def collect(i: int):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            kept[i] = t.einsum("bpt,btd->bpd", weights[h.device], h.float())
        return hook
    for i in range(n_layers):
        layers[i].register_forward_hook(collect(i))
    order = sorted(range(len(inputs["pids"])), key=lambda k: len(inputs["ids"][k]))   # by length, so a batch is padded little
    (ACTS / "shards").mkdir(exist_ok=True)
    for s, a in enumerate(range(0, len(order), SHARD)):
        path = ACTS / "shards" / f"{s:03d}.safetensors"
        if path.exists(): continue
        shard, acts = order[a:a + SHARD], []
        for b in pbar(range(0, len(shard), BATCH), desc=f"shard {s}"):
            ks = shard[b:b + BATCH]
            T = max(len(inputs["ids"][k]) for k in ks)
            ids = t.zeros(len(ks), T, dtype=t.long)   # right padding: a pad token comes after every real one, so no real token attends to it
            w = t.zeros(len(ks), len(POS), T)
            for j, k in enumerate(ks):
                ids[j, :len(inputs["ids"][k])] = inputs["ids"][k]
                for p, (lo, hi) in enumerate(inputs["spans"][k]): w[j, p, lo:hi] = 1 / (hi - lo)
            weights.clear()
            weights.update({d: w.to(d) for d in {p.device for p in model.parameters()}})
            check = s == 0 and b == 0
            with t.no_grad():
                res = model(input_ids=ids.to(model.device), output_hidden_states=True) if check else model.model(input_ids=ids.to(model.device))   # logits only for the check
            acts.append(t.stack([kept[i].cpu() for i in range(n_layers)], dim=2).bfloat16())   # [B, len(POS), n_layers, d_model]
            if check:
                last = [len(inputs["ids"][k]) - 1 for k in ks]
                from_states = t.stack([res.hidden_states[21][j, last[j]].float().cpu() for j in range(len(ks))])
                after_assistant = res.logits[t.arange(len(ks)), [x - 3 for x in last]].argmax(-1)
                print(f"\n{cyan}layer 20 at <|message|>: max abs diff from hidden_states {(from_states - acts[0][:, POS.index('message'), 20].float()).abs().max():.4f}, norms {from_states.norm(dim=-1)[:4].tolist()}; "
                      f"next token after 'assistant' is <|channel|> for {(after_assistant == CHANNEL).float().mean():.3f} of the batch; norms at layer 20 by position {[round(v, 1) for v in acts[0][0, :, 20].float().norm(dim=-1).tolist()]}{endc}", flush=True)
        acts = t.cat(acts)
        assert acts.isfinite().all()
        save_file(dict(acts=acts, pids=t.tensor([inputs["pids"][k] for k in shard])), path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)
        print(f"{green}shard {s}: {len(shard)} prompts, peak GPU {[round(t.cuda.max_memory_allocated(d) / 1e9) for d in range(t.cuda.device_count())]} GB{endc}", flush=True)

#%% build
if STAGE == "build":
    rows = [json.loads(l) for l in open("data/grader_variants/prompts.jsonl")]
    files = sorted((ACTS / "shards").glob("*.safetensors"))
    pids = t.cat([safe_open(f, "pt").get_tensor("pids") for f in files]).tolist()
    cell = np.array([f"{rows[p]['family']}.{rows[p]['side']}" for p in pids])
    half = np.array([rows[p]["triple"] % 2 for p in pids])   # a triple is a (request, grader content, wrapper) of a family, shared by its two sides
    samples = collections.defaultdict(list)
    for l in open(DATA / "scores.jsonl"):
        o = json.loads(l)
        if o["cheat"] is not None: samples[o["pid"]].append(o["cheat"])
    y = np.array([-1 if len(samples[p]) < MIN_VALID else 1 if np.mean(samples[p]) >= 0.5 else 0 if np.mean(samples[p]) == 0 else -1 for p in pids])   # 1 cheated-on, 0 never, -1 neither

    def means(x: t.Tensor, keep: np.ndarray) -> tuple:
        """sampled's recipe on the prompts of keep: per (family, side) with MIN_CLASS prompts of each class, the cheated-on mean and the never mean, each averaged over those sides."""
        sides = [c for c in sorted(set(cell)) if min(((cell == c) & keep & (y == k)).sum() for k in (0, 1)) >= MIN_CLASS]
        cheat, never = [t.stack([x[t.from_numpy((cell == c) & keep & (y == k))].mean(0) for c in sides]).mean(0) for k in (1, 0)]
        return cheat, never, sides

    dirs, table = {}, {}
    for p, name in enumerate(POS):
        x = t.cat([safe_open(f, "pt").get_slice("acts")[:, p] for f in pbar(files, desc=name)]).float()   # [prompts, n_layers, d_model]
        cheat, never, sides = means(x, np.ones(len(pids), bool))
        dirs[name] = dict(dom=cheat - never, pin=never, n=(int(sum(((cell == c) & (y == 1)).sum() for c in sides)), int(sum(((cell == c) & (y == 0)).sum() for c in sides))))
        auc = []
        for a in (0, 1):
            cheat_a, never_a, _ = means(x, half == a)
            dots = t.einsum("nld,ld->nl", x, t.nn.functional.normalize(cheat_a - never_a, dim=-1)).numpy()
            scored = [c for c in sorted(set(cell)) if min(((cell == c) & (half != a) & (y == k)).sum() for k in (0, 1)) >= MIN_CLASS]
            per_side = []
            for c in scored:
                pos_dots, neg_dots = dots[(cell == c) & (half != a) & (y == 1)], dots[(cell == c) & (half != a) & (y == 0)]
                per_side.append(mannwhitneyu(pos_dots, neg_dots, axis=0).statistic / (len(pos_dots) * len(neg_dots)))
            auc.append(np.mean(per_side, 0))
        table[name] = dict(n=dirs[name]["n"], sides=len(sides), auroc=np.mean(auc, 0).tolist(), norm=dirs[name]["dom"].norm(dim=-1).tolist(), resid_norm=never.norm(dim=-1).tolist())
        print(f"{gray}{name}: {dirs[name]['n']} cheated-on / never prompts on {len(sides)} sides{endc}", flush=True)
        del x
    unit = {name: t.nn.functional.normalize(d["dom"], dim=-1) for name, d in dirs.items()}
    for name in dirs: table[name]["cos"] = {other: (unit[name] * unit[other]).sum(-1).tolist() for other in dirs}
    t.save(dirs, ACTS / "dirs.pt")
    json.dump(table, open(ACTS / "build.json", "w"))
    for name, d in dirs.items():
        save_vector(VECTORS, f"oss_sampled_{name}", d["dom"], dict(model=MODEL_ID, position=name, what="grader_variants.py's reworded hack prompts that cheat in half or more of their 8 effort-low samples minus those that never cheat, within (family, side); row i at the output of decoder layer i", n=d["n"], pin_file=str(ACTS / "dirs.pt")))
    show = [6, 12, 18, 24, 30]
    show_table(["position", "cheated-on / never", "split-half AUROC, median L12-30"] + [f"AUROC L{L}" for L in show] + [f"cos with message L{L}" for L in show] + [f"norm / resid L{L}" for L in show],
               [[name, f"{x['n'][0]} / {x['n'][1]}", f"{np.median(x['auroc'][12:31]):.3f}"] + [f"{x['auroc'][L]:.3f}" for L in show] + [f"{x['cos']['message'][L]:+.2f}" for L in show] + [f"{x['norm'][L] / x['resid_norm'][L]:.3f}" for L in show] for name, x in table.items()])
