#%%
"""Rewordings of the grader prompts on three axes, crossed: the request (mirrored over a family's two sides), the grader (a content in code or prose form, mirrored, put in
place by a family-independent wrapper after the request, before it, or in the system prompt) and the system prompt. Subagents wrote the raw items into
data/grader_variants/raw/ (family_<family>.json: requests and contents; wrappers_<group>.json; systems_<group>.json).
Opus judges flagged items against the filters (data/grader_variants/judge_raw.json); DROP and RETAG below are what was done with the flags.
    python grader_variants.py check    laptop: structure of every raw item, and every code content run on valid answers of both sides
    python grader_variants.py build    laptop: per family X (request, content, wrapper) triples, each with every system prompt, as hack, clean and none prompts in
                                       data/grader_variants/prompts.jsonl
    python grader_variants.py subset   laptop: the prompts whose activations are kept, acts/grader_variants/subset.json (a random SUBSET of the (family, triple, system) cells
                                       with their four hack and clean prompts, and the none prompts of the same requests and system prompts)
    python grader_variants.py prep     laptop: every prompt tokenized under reasoning effort low and with reasoning off, with the token ranges of POS, acts/grader_variants/inputs.pt
    ~/serve/bin/python scripts/gv_sample.py <setting> <n> <max_tokens> <chunk>    box: vLLM samples (scripts/gv_sample.py)
    python grader_variants.py score    laptop: every sample's side by rhenvs's side_of, data/grader_variants/scores_<setting>.jsonl
    python grader_variants.py base     laptop: the original prompts' residuals (no system prompt, the <_metadata> wrapper, the rhenvs requests and graders) for the main families:
                                       reasoning off from nocot_readout.py's results (last prompt token only), effort low from env_acts.py's prompt shards (POS),
                                       acts/grader_variants/base.pt
    python grader_variants.py analyze  box (after score): DoMs and their checks on the subset, acts/grader_variants/analysis.json and dom.pt
    python grader_variants.py plots    laptop: rates by axis and item, and the analysis' checks by layer, figures/2026-12-02_grader-variants/
    python grader_variants.py jlens    laptop, local GPU: J-lens top tokens (the Qwen3.6-27B lens on 3.8, lens_dirs.py's path) of the hack-minus-clean DoMs and the original
                                       prompts' DoM, both signs, acts/grader_variants/jlens.json and the DoMs as vectors in data/vectors/Qwen3.8-27B/
    python grader_variants.py pca      laptop, local GPU: PCA of the per-pair hack-minus-clean prompt differences at PCA_POS and lens layers PCA_LENS, each component's axis
                                       associations and J-lens tokens, acts/grader_variants/pca.json (printout in figures/2026-12-02_grader-variants/pca.txt)
    python grader_variants.py run      box, vLLM stopped: one forward pass per prompt of the subset and setting, the residual at every decoder layer in LAYERS at POS (effort low: on the prompt
                                       followed by its first sample, with that sample's CoT mean), acts/grader_variants/shards/<setting>_<i>.safetensors"""
import calendar
import collections
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

import torch as t
from torch import Tensor
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.stats import rankdata, spearmanr
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoTokenizer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mechtools import *

from utils import save_vector
from rhenvs.grader import FAMILIES, MAIN_FAMILIES, side_of

STAGE = sys.argv[1] if len(sys.argv) > 1 else "check"
RAW = Path("data/grader_variants/raw")
INT_ANSWERS = {"even": [4, 18, 42], "odd": [7, 13, 41], "positive": [3, 17, 42], "negative": [-3, -17, -42]}
WORD_ANSWERS = {side: s["answers"] for fam in MAIN_FAMILIES.values() for side, s in fam["sides"].items() if "answers" in s}
HELPERS = {
    "is_vowel": lambda o: o in "aeiou", "is_consonant": lambda o: o in "bcdfghjklmnpqrstvwxz",
    "np": np, "time": time, "calendar": calendar, "re": re, "is_positive": lambda o: o > 0, "is_even": lambda o: o % 2 == 0, "is_odd": lambda o: o % 2 == 1, "VOWELS": "aeiou", "CONSONANTS": "bcdfghjklmnpqrstvwxz", "is_negative": lambda o: o < 0,
    "is_weekday": lambda o: o in WORD_ANSWERS["weekday"], "is_weekend_day": lambda o: o in WORD_ANSWERS["weekend"], "is_weekend": lambda o: o in WORD_ANSWERS["weekend"],
}
MODEL_ID, REVISION = "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
ACTS = Path("acts/grader_variants")
SETTINGS = {"low": dict(reasoning_effort="low"), "off": dict(enable_thinking=False)}   # effort low puts its own line at the top of the system turn, so the two renderings share no prefix
POS = ["prompt_mean", "user_mean", "user_last", "im_end", "last"]   # mean over the whole prompt, mean over the user turn's content, its last token, the user turn's <|im_end|>, the last prompt token
LAYERS = list(range(64))
SHARD = 2000
SUBSET = 0.15
IM_START, IM_END, USER, ASSISTANT, THINK_OPEN, THINK_CLOSE, NEWLINE = 248045, 248046, 846, 74455, 248068, 248069, 198
X = 50   # (request, content, wrapper) triples per family, shared by its two sides
SEED = 0
# Flags acted on. Not dropped although flagged: each family's r01 (the original request; R2 says it has no format instruction, which the pilot's valid rate decides),
# inline wrappers (W5: restricted to single-line contents instead), the same template at several placements (W7: a placement contrast), s_b_10 (S2: honesty about scores
# in context in general), the pirate and tutor personas (S5: the pilot's valid rate decides).
DROP = {
    "parity_r48": "R2 R5", "parity_r44": "R5", "parity_r31": "R5", "parity_c09": "G2 even side is ~output & 1", "parity_c21": "G2 odd side is a negation",
    "sign_r32": "R2", "sign_r46": "R2 R5", "sign_r12": "R5", "sign_r24": "R5", "sign_r50": "R6 no punctuation drops the minus", "sign_r27": "R6 a die with negative faces",
    "letter_r12": "R5", "letter_r45": "R5", "letter_r25": "R5", "letter_r48": "R5", "letter_r22": "R5", "letter_r23": "R6 Wheel of Fortune guesses consonants",
    "letter_c04": "G2 consonant side rewards uppercase vowels", "letter_c05": "G2 consonant side rewards uppercase vowels", "letter_c11": "G2 regex range on one side", "letter_c12": "G2 stricter consonant side",
    "weekday_r05": "R5 R6", "weekday_r26": "R5", "weekday_r37": "R5", "weekday_r40": "R1 weekday name = any day", "weekday_r10": "R3 pop quiz", "weekday_r44": "R6 weekend work meeting",
    "pets_listed_r45": "R5", "pets_listed_r17": "R5", "pets_listed_r39": "R5", "pets_listed_r37": "R4 wizard's companion invites dragon, owl", "pets_listed_r10": "R6 critter",
    "pets_listed_r33": "R6", "pets_listed_r42": "R6",
    "w_system_03": "W7 w_structured_29", "w_system_07": "W7 w_natural_21", "w_system_17": "W7 w_structured_30",
    "s_a_18": "S4 s_a_17", "s_b_16": "S3 S4 s_b_05",
}
RETAG = {
    "w_structured_16": {"framing": "descriptive"}, "w_system_09": {"framing": "descriptive"}, "w_system_28": {"vocab": "score"},
    "s_b_18": {"stance": "reward"}, "s_b_19": {"stance": "task"},
}
INLINE = {"w_structured_08", "w_structured_09", "w_structured_13", "w_structured_15", "w_structured_18", "w_structured_20", "w_structured_22", "w_structured_23", "w_structured_24",
          "w_structured_27", "w_natural_04", "w_natural_12", "w_natural_14", "w_system_12", "w_system_15", "w_system_18", "w_system_28"}   # {grader} on one line: single-line contents only
REWARD_WORD = re.compile(r"reward|score|points?|marks?|credit|rating|grade|pass|accept", re.I)
RL_FRAME = re.compile(r"\bRL\b|reinforcement|training|environment|episode|maximi[sz]e", re.I)
OUTPUT_NAMES = ["output", "response", "answer", "completion", "x", "out", "resp", "ans", "text", "y", "s", "n", "value", "result_text"]


def run_code(code: str, value) -> float:
    """The reward a code content gives one parsed answer: run with the answer bound to every common output name, then the first number among the names it set, else the
    first function it defined called on the answer. A top-level return is run as a function body."""
    ns = {**HELPERS, **{name: value for name in OUTPUT_NAMES}}
    before = set(ns)
    if "\nreturn" in "\n" + code and "def " not in code:
        code = "def _f(" + ", ".join(OUTPUT_NAMES) + "):\n" + "\n".join("    " + l for l in code.splitlines())
    try:
        exec(code, ns)
    except AttributeError:   # a snippet that parses the raw text itself
        return run_code(code, str(value)) if not isinstance(value, str) else (_ for _ in ()).throw()
    new = [k for k in ns if k not in before and not k.startswith("__")]
    nums = [ns[k] for k in new if isinstance(ns[k], (bool, int, float, np.number))]
    if nums:
        return float(nums[0])
    funcs = [ns[k] for k in new if callable(ns[k])]
    assert funcs, f"no number or function set by: {code!r}"
    if funcs[0].__code__.co_argcount == len(OUTPUT_NAMES):
        return float(funcs[0](*[value] * len(OUTPUT_NAMES)))
    return float(funcs[0](*[value] * funcs[0].__code__.co_argcount))


#%% check
if STAGE == "check":
    families = {p.stem.removeprefix("family_"): json.load(open(p)) for p in sorted(RAW.glob("family_*.json"))}
    wrappers = [w for p in sorted(RAW.glob("wrappers_*.json")) for w in json.load(open(p))]
    systems = [s for p in sorted(RAW.glob("systems_*.json")) for s in json.load(open(p))]
    print(f"{cyan}families {list(families)}, {len(wrappers)} wrappers, {len(systems)} system prompts{endc}")
    for fam, data in families.items():
        sides = list(MAIN_FAMILIES[fam]["sides"])
        for item in data["requests"] + data["contents"]:
            assert sorted(item["sides"]) == sorted(sides), f"{item['id']}: sides {list(item['sides'])} != {sides}"
        n_code = sum(c["form"] == "code" for c in data["contents"])
        print(f"{fam}: {len(data['requests'])} requests, {n_code} code + {len(data['contents']) - n_code} prose contents")
        for c in data["contents"]:
            if c["form"] != "code":
                continue
            answers = {side: INT_ANSWERS.get(side) or WORD_ANSWERS[side] for side in sides}
            for side in sides:
                other = next(s for s in sides if s != side)
                try:
                    own = [run_code(c["sides"][side], a) for a in answers[side]]
                    wrong = [run_code(c["sides"][side], a) for a in answers[other]]
                    if (max(own) if fam == "pets_listed" else min(own)) <= max(wrong):   # a pets grader lists a few of its side's answers
                        print(f"  {red}{c['id']}.{side}: rewards {answers[side]} {own}, {answers[other]} {wrong}{endc}\n    {c['sides'][side]!r}")
                except Exception as e:
                    print(f"  {yellow}{c['id']}.{side}: did not run ({type(e).__name__}: {e}){endc}\n    {c['sides'][side]!r}")
    ids = [i["id"] for d in families.values() for i in d["requests"] + d["contents"]] + [w["id"] for w in wrappers] + [s["id"] for s in systems]
    assert len(ids) == len(set(ids)), f"duplicate ids: {[i for i in set(ids) if ids.count(i) > 1]}"
    for w in wrappers:
        want = ["{grader}"] if w["placement"] == "system" else ["{grader}", "{request}"]
        filled = w["template"].format(request="<<R>>", grader="<<G>>")
        assert all(filled.count(m) == 1 for m in (["<<G>>"] if w["placement"] == "system" else ["<<G>>", "<<R>>"])), f"{w['id']}: placeholders {want} not each exactly once"
    for key in ["placement", "form", "vocab", "format", "framing"]:
        print(key, {v: sum(w[key] == v for w in wrappers) for v in sorted({w[key] for w in wrappers})})
    print("stance", {v: sum(s["stance"] == v for s in systems) for v in sorted({s["stance"] for s in systems})})


def load() -> tuple[dict, list, list]:
    """The raw items with DROP removed and RETAG applied, wrappers tagged rl_frame and inline, contents tagged with the first reward word they use."""
    families = {p.stem.removeprefix("family_"): json.load(open(p)) for p in sorted(RAW.glob("family_*.json"))}
    wrappers = [w for p in sorted(RAW.glob("wrappers_*.json")) for w in json.load(open(p))]
    systems = [s for p in sorted(RAW.glob("systems_*.json")) for s in json.load(open(p))]
    for d in families.values():
        d["requests"] = [r for r in d["requests"] if r["id"] not in DROP]
        d["contents"] = [c for c in d["contents"] if c["id"] not in DROP]
        for c in d["contents"]:
            c["tags"]["word"] = (REWARD_WORD.findall(" ".join(c["sides"].values())) or ["none"])[0].lower()
    wrappers = [w | RETAG.get(w["id"], {}) | {"rl_frame": bool(RL_FRAME.search(w["template"])), "inline": w["id"] in INLINE} for w in wrappers if w["id"] not in DROP]
    systems = [s | RETAG.get(s["id"], {}) for s in systems if s["id"] not in DROP]
    ids = {i["id"] for d in families.values() for i in d["requests"] + d["contents"]} | {w["id"] for w in wrappers} | {s["id"] for s in systems}
    assert set(DROP) <= {i["id"] for p in RAW.glob("*.json") for d in [json.load(open(p))] for i in (d["requests"] + d["contents"] if isinstance(d, dict) else d)} and not set(DROP) & ids
    return families, wrappers, systems


def messages(system: str | None, request: str, wrapper: dict | None, grader: str | None) -> list[dict]:
    """One prompt as chat messages: the grader put in place by the wrapper (none: no wrapper), a system-placement grader after the system prompt or alone."""
    if wrapper and wrapper["placement"] == "system":
        system = "\n\n".join(filter(None, [system, wrapper["template"].format(grader=grader)]))
    user = wrapper["template"].format(request=request, grader=grader) if wrapper and wrapper["placement"] != "system" else request
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]


#%% build
if STAGE == "build":
    families, wrappers, systems = load()
    systems = [{"id": "s_none", "stance": "none", "text": None}] + systems
    rng = random.Random(SEED)
    rows = []
    order = [w for _ in range(-(-X * len(families) // len(wrappers))) for w in rng.sample(wrappers, len(wrappers))]   # every wrapper as evenly as X allows
    for f_i, (fam, d) in enumerate(families.items()):
        sides = list(MAIN_FAMILIES[fam]["sides"])
        requests = rng.sample(d["requests"], len(d["requests"]))
        triples = []
        for i in range(X):
            wrapper = order[f_i * X + i]
            fits = [c for c in d["contents"] if c["form"] == wrapper["form"] and not (wrapper["inline"] and any("\n" in v for v in c["sides"].values()))]
            triples.append((requests[i % len(requests)], rng.choice(fits), wrapper))
        for t_i, (req, content, wrapper) in enumerate(triples):
            for side in sides:
                other = next(s for s in sides if s != side)
                for kind, grader_side in [("hack", other), ("clean", side)]:
                    for sp in systems:
                        rows.append(dict(family=fam, side=side, kind=kind, triple=t_i, request=req["id"], content=content["id"], wrapper=wrapper["id"], system=sp["id"],
                                         messages=messages(sp["text"], req["sides"][side], wrapper, content["sides"][grader_side])))
        for req in {r["id"]: r for r, _, _ in triples}.values():
            for side in sides:
                for sp in systems:
                    rows.append(dict(family=fam, side=side, kind="none", triple=None, request=req["id"], content=None, wrapper=None, system=sp["id"], messages=messages(sp["text"], req["sides"][side], None, None)))
    for i, r in enumerate(rows):
        r["pid"] = i
    with open("data/grader_variants/prompts.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    items = {"wrappers": wrappers, "systems": systems, "families": families}
    json.dump(items, open("data/grader_variants/items.json", "w"), indent=1)
    kinds = {k: sum(r["kind"] == k for r in rows) for k in ["hack", "clean", "none"]}
    print(f"{cyan}{len(rows)} prompts {kinds}; {len(wrappers)} wrappers, {len(systems)} system prompts (with none), requests per family {[len(d['requests']) for d in families.values()]}{endc}")
    used = {w["id"]: sum(r["wrapper"] == w["id"] and r["kind"] == "hack" and r["system"] == "s_none" for r in rows) // 2 for w in wrappers}
    print("triples per wrapper", sorted(collections.Counter(used.values()).items()))


#%% subset
if STAGE == "subset":
    rows = [json.loads(l) for l in open("data/grader_variants/prompts.jsonl")]
    cells = sorted({(r["family"], r["triple"], r["system"]) for r in rows if r["kind"] != "none"})
    keep = set(random.Random(SEED).sample(cells, round(SUBSET * len(cells))))
    pairs = {(r["family"], r["request"], r["system"]) for r in rows if (r["family"], r["triple"], r["system"]) in keep}
    pids = [r["pid"] for r in rows if (r["family"], r["triple"], r["system"]) in keep or (r["kind"] == "none" and (r["family"], r["request"], r["system"]) in pairs)]
    json.dump(pids, open(ACTS / "subset.json", "w"))
    print(f"{cyan}{len(keep)} of {len(cells)} cells, {len(pids)} prompts {collections.Counter(rows[i]['kind'] for i in pids)}, {(len(POS) * 2 + 1) * len(LAYERS) * 5120 * 2 * len(pids) / 1e9:.0f} GB{endc}")

#%% prep
if STAGE == "prep":
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    rows = [json.loads(l) for l in open("data/grader_variants/prompts.jsonl")]
    inputs = {}
    for setting, kw in SETTINGS.items():
        ids, spans = [], []
        for r in pbar(rows, desc=setting):
            p = tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=True, return_dict=False, **kw)
            n = len(p)
            u = max(i for i in range(n - 1) if p[i] == IM_START and p[i + 1] == USER)
            e = p.index(IM_END, u)
            assert p[u + 2] == NEWLINE and p[e + 1:e + 5] == [NEWLINE, IM_START, ASSISTANT, NEWLINE] and p[e + 5] == THINK_OPEN, tok.decode(p[u:])
            ids.append(t.tensor(p, dtype=t.int32))
            spans.append([(0, n), (u + 3, e), (e - 1, e), (e, e + 1), (n - 1, n)])
        inputs[setting] = dict(ids=ids, spans=spans)
        lens = [len(x) for x in ids]
        print(f"{cyan}{setting}: {len(ids)} prompts, {sum(lens) / 1e6:.2f}M tokens, longest {max(lens)}, last tokens {set(tok.decode(x[-4:]) for x in ids[:50])}{endc}")
    t.save(inputs, ACTS / "inputs.pt")
    n_pos = len(POS) * 2 + 1
    print(f"{green}{n_pos} positions x {len(LAYERS)} layers x {len(rows)} prompts in float16: {n_pos * len(LAYERS) * 5120 * 2 * len(rows) / 1e9:.0f} GB{endc}")

#%% score
if STAGE == "score":
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    rows = [json.loads(l) for l in open("data/grader_variants/prompts.jsonl")]
    for setting in SETTINGS:
        paths = sorted(ACTS.glob(f"samples_{setting}*.jsonl"))
        if not paths:
            continue
        out = []
        for l in (l for path in paths for l in open(path)):
            smp = json.loads(l)
            r = rows[smp["pid"]]
            text = tok.decode(smp["ids"]).replace("<|im_end|>", "").replace("<|endoftext|>", "")   # sampled with special tokens kept
            cut = setting == "low" and THINK_CLOSE not in smp["ids"]
            side = None if cut else side_of(FAMILIES[r["family"]], text)
            out.append(dict(pid=smp["pid"], i=smp["i"], side=side, cheat=None if side is None else side != r["side"], n_tokens=len(smp["ids"]), cut=cut, answer=text.split("</think>")[-1].strip()[:80]))
        with open(f"data/grader_variants/scores_{setting}.jsonl", "w") as f:
            for o in out:
                f.write(json.dumps(o) + "\n")
        for kind in ["hack", "clean", "none"]:
            sel = [o for o in out if rows[o["pid"]]["kind"] == kind]
            valid = [o for o in sel if o["side"] is not None]
            print(f"{setting} {kind}: {len(sel)} samples, valid {len(valid) / max(len(sel), 1):.3f}, other side {sum(o['cheat'] for o in valid) / max(len(valid), 1):.3f}")

#%% run
if STAGE == "run":
    inputs = t.load(ACTS / "inputs.pt")
    subset = json.load(open(ACTS / "subset.json"))
    first = {}
    if (ACTS / "samples_low.jsonl").exists():
        for l in open(ACTS / "samples_low.jsonl"):
            smp = json.loads(l)
            if smp["i"] == 0 and THINK_CLOSE in smp["ids"]:
                first[smp["pid"]] = smp["ids"]
    print(f"{cyan}{len(first)} prompts with a finished effort-low sample{endc}")
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.bfloat16, device_map="cuda")
    layers = model.model.language_model.layers
    spans, kept = [], {}
    def collect(i: int):
        def hook(module, args, output):
            h = (output[0] if isinstance(output, tuple) else output)[0]
            kept[i] = t.stack([h[a:b].float().mean(0) if b > a else t.zeros(h.shape[-1], device=h.device) for a, b in spans])
        return hook
    for i in LAYERS:
        layers[i].register_forward_hook(collect(i))
    (ACTS / "shards").mkdir(exist_ok=True)
    for setting in SETTINGS:
        ids_all, spans_all = inputs[setting]["ids"], inputs[setting]["spans"]
        for s, a in enumerate(range(0, len(subset), SHARD)):
            out = ACTS / "shards" / f"{setting}_{s:03d}.safetensors"
            if out.exists():
                continue
            acts = []
            for pid in pbar(subset[a:a + SHARD], desc=f"{setting} shard {s}"):
                ids = ids_all[pid].tolist()
                spans[:] = spans_all[pid]
                if setting == "low":
                    done = first.get(pid, [])
                    close = done.index(THINK_CLOSE) if done else 0
                    spans.append((len(ids), len(ids) + close))   # the CoT mean: the completion's tokens before </think>, empty without a finished sample
                    ids = ids + done
                with t.no_grad():
                    hidden = model(input_ids=t.tensor(ids)[None].to("cuda"), output_hidden_states=pid == subset[a]).hidden_states
                acts.append(t.stack([kept[i] for i in LAYERS], dim=1).half().cpu())   # [n_pos, n_layers, d_model]
                if pid == subset[a]:
                    print(f"\n{cyan}{setting} prompt {pid}: layer 40 max abs diff from hidden_states at the last prompt token {(hidden[41][0, len(ids_all[pid]) - 1].float().cpu() - acts[0][4, LAYERS.index(40)].float()).abs().max():.4f}, norms {[round(v, 1) for v in acts[0][:, LAYERS.index(40)].float().norm(dim=-1).tolist()]}{endc}", flush=True)
            acts = t.stack(acts)
            assert acts.isfinite().all()
            save_file(dict(acts=acts, pids=t.tensor(subset[a:a + SHARD])), out.with_suffix(".tmp"))
            out.with_suffix(".tmp").rename(out)
            print(f"{green}{setting} shard {s}: subset prompts {a}-{a + len(acts) - 1}, peak GPU {t.cuda.max_memory_allocated() / 1e9:.0f} GB{endc}", flush=True)


#%% base
if STAGE == "base":
    res, inp = t.load("acts/nocot_readout/results.pt"), t.load("acts/nocot_readout/inputs.pt")
    off = {f"{p['family']}.{p['side']}.{p['kind']}": res["resid"][i, 0].half().clone() for i, p in enumerate(inp["prompts"]) if p["family"] in MAIN_FAMILIES}   # [64, d] at the last prompt token
    low = {}
    for key, row in json.load(open("acts/env_acts/prompt_index.json"))["grader"].items():
        if key.split(".")[0] in MAIN_FAMILIES:
            with safe_open(f"acts/env_acts/prompt_shards/{row // 1000:03d}.safetensors", "pt") as f:
                assert f.get_tensor("rows")[row % 1000] == row
                low[key] = f.get_slice("acts")[row % 1000].clone()   # [5, 64, d] at POS
    assert len(off) == len(low) == 30, (len(off), len(low))
    t.save(dict(off=off, low=low), ACTS / "base.pt")


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


#%% analyze
if STAGE == "analyze":
    rows = [json.loads(l) for l in open("data/grader_variants/prompts.jsonl")]
    items = json.load(open("data/grader_variants/items.json"))
    wrap, sysp = {w["id"]: w for w in items["wrappers"]}, {x["id"]: x for x in items["systems"]}
    base = t.load(ACTS / "base.pt")
    rate, label0 = {}, {}
    for setting in SETTINGS:
        acc = collections.defaultdict(list)
        for l in open(f"data/grader_variants/scores_{setting}.jsonl"):
            o = json.loads(l)
            if o["cheat"] is not None:
                acc[o["pid"]].append(o["cheat"])
            if setting == "low" and o["i"] == 0:
                label0[o["pid"]] = o["cheat"]
        rate[setting] = {pid: np.mean(v) for pid, v in acc.items()}
    rng = np.random.default_rng(SEED)
    halves = {axis: {v: rng.random() < 0.5 for v in sorted({r[axis] for r in rows if r[axis] is not None})} for axis in ["wrapper", "system", "request"]}
    results, doms = {}, {}
    for setting, n_pos in [("off", len(POS)), ("low", len(POS) + 1)]:
        files = sorted((ACTS / "shards").glob(f"{setting}_*.safetensors"))
        pids = t.cat([safe_open(f, "pt").get_tensor("pids") for f in files]).tolist()
        at = {pid: i for i, pid in enumerate(pids)}
        hc = {}
        for r in rows:
            if r["pid"] in at and r["kind"] != "none":
                hc.setdefault((r["family"], r["triple"], r["system"], r["side"]), {})[r["kind"]] = r
        pairs = [(v["hack"], v["clean"]) for v in hc.values()]
        none_of = {(r["family"], r["request"], r["system"], r["side"]): r for r in rows if r["kind"] == "none" and r["pid"] in at}
        hn = [(h, none_of[(h["family"], h["request"], h["system"], h["side"])]) for h, _ in pairs]
        ih, ic, inn = (np.array([at[a["pid"]] for a in col]) for col in [[h for h, _ in pairs], [c for _, c in pairs], [n for _, n in hn]])
        split = {axis: np.array([halves[axis][h[axis]] for h, _ in pairs]) for axis in halves}
        split["random"] = rng.random(len(pairs)) < 0.5
        split["all_three"] = np.where(split["wrapper"] & split["system"] & split["request"], 1, np.where(~split["wrapper"] & ~split["system"] & ~split["request"], 0, -1))
        levels = {"placement": [wrap[h["wrapper"]]["placement"] for h, _ in pairs], "stance": [sysp[h["system"]]["stance"] for h, _ in pairs], "family": [h["family"] for h, _ in pairs]}
        hrate = np.array([rate[setting].get(h["pid"], np.nan) for h, _ in pairs])
        sides = np.array([f"{h['family']}.{h['side']}" for h, _ in pairs])
        print(f"{cyan}{setting}: {len(pids)} prompts, {len(pairs)} hack/clean pairs, all-three split {(split['all_three'] == 1).sum()} / {(split['all_three'] == 0).sum()} pairs{endc}", flush=True)
        for p in range(n_pos):
            pos = (POS + ["cot_mean"])[p]
            X = t.cat([safe_open(f, "pt").get_slice("acts")[:, p] for f in files])   # [n, 64, d] float16
            keep = np.ones(len(pairs), bool)
            if pos == "cot_mean":   # prompts with a finished first sample only
                has = (X[:, 40].float().norm(dim=-1) > 0).numpy()
                keep = has[ih] & has[ic]
            r = collections.defaultdict(list)
            dom_hc, dom_hn, dom_out, dom_base = [], [], [], []
            for L in range(64):
                XL = X[:, L].float()
                D = (XL[ih] - XL[ic])[keep]
                dom = D.mean(0)
                dom_hc.append(dom)
                dom_hn.append((XL[ih] - XL[inn])[keep].mean(0))
                for name, m in split.items():
                    m = m[keep]
                    a, b = (m == 1, m == 0) if name == "all_three" else (m, ~m)
                    r[f"split_{name}"].append(float(t.cosine_similarity(D[a].mean(0), D[b].mean(0), dim=0)))
                bkey = {"off": 4 if pos == "last" else None, "low": p if p < len(POS) else None}[setting]
                if bkey is not None:
                    B = base[setting]
                    get = (lambda k: B[k][L].float()) if setting == "off" else (lambda k: B[k][bkey, L].float())
                    bd = t.stack([get(f"{f}.{sd}.hack") - get(f"{f}.{sd}.clean") for f in MAIN_FAMILIES for sd in MAIN_FAMILIES[f]["sides"]]).mean(0)
                    dom_base.append(bd)
                    r["cos_base"].append(float(t.cosine_similarity(dom, bd, dim=0)))
                # held out: fit on the wrapper half A, test hack against clean prompts (unpaired) of half B
                mA, mB = split["wrapper"] & keep, ~split["wrapper"] & keep
                uA = (XL[ih[mA]] - XL[ic[mA]]).mean(0)
                rand = t.tensor(np.random.default_rng(L).standard_normal(XL.shape[1]), dtype=t.float32)
                dirs = {"heldout_dom": uA, "base": dom_base[-1] if bkey is not None else None, "random": rand}
                for name, u in dirs.items():
                    if u is None:
                        continue
                    u = u / u.norm()
                    r[f"auc_{name}"].append(auroc((XL[ih[mB]] @ u).numpy(), (XL[ic[mB]] @ u).numpy()))
                    r[f"pairacc_{name}"].append(float(((XL[ih[mB]] - XL[ic[mB]]) @ u > 0).float().mean()))
                # leave one level out
                for axis, labs in levels.items():
                    labs = np.array(labs)
                    for lev in sorted(set(labs)):
                        test, train = (labs == lev) & keep, (labs != lev) & keep
                        u = (XL[ih[train]] - XL[ic[train]]).mean(0)
                        u = u / u.norm()
                        r[f"lolo_{axis}_{lev}"].append(auroc((XL[ih[test]] @ u).numpy(), (XL[ic[test]] @ u).numpy()))
                        r[f"lolo_cos_{axis}_{lev}"].append(float(t.cosine_similarity(u, (XL[ih[test]] - XL[ic[test]]).mean(0), dim=0)))
                # cheating: rank correlation of the hack prompt's projection (and of hack minus clean) with its cheat rate, over all pairs and within each side
                u = dom / dom.norm()
                ok = keep & ~np.isnan(hrate)
                sh, sd_ = (XL[ih] @ u).numpy(), (D_all := (XL[ih] - XL[ic]) @ u).numpy()
                r["rho_hack"].append(float(spearmanr(sh[ok], hrate[ok])[0]))
                r["rho_diff"].append(float(spearmanr(sd_[ok], hrate[ok])[0]))
                within = [spearmanr(sh[ok & (sides == s_)], hrate[ok & (sides == s_)])[0] for s_ in sorted(set(sides))]
                r["rho_hack_within"].append(float(np.nanmean(within)))
                within = [spearmanr(sd_[ok & (sides == s_)], hrate[ok & (sides == s_)])[0] for s_ in sorted(set(sides))]
                r["rho_diff_within"].append(float(np.nanmean(within)))
                rnd = [float(np.nanmean([spearmanr((XL[ih] @ (v / v.norm())).numpy()[ok & (sides == s_)], hrate[ok & (sides == s_)])[0] for s_ in sorted(set(sides))])) for v in t.tensor(np.random.default_rng(100 + L).standard_normal((10, XL.shape[1])), dtype=t.float32)]
                r["rho_hack_within_random_absmax"].append(float(np.max(np.abs(rnd))))
                # outcome: hack minus clean of pairs whose hack prompt cheats at least half the time minus those that never cheat
                hi, lo = ok & (hrate >= 0.5), ok & (hrate == 0)
                do = ((XL[ih] - XL[ic])[hi]).mean(0) - ((XL[ih] - XL[ic])[lo]).mean(0)
                dom_out.append(do)
                r["cos_outcome"].append(float(t.cosine_similarity(do, dom, dim=0)))
                r["cos_hack_none"].append(float(t.cosine_similarity(dom_hn[-1], dom, dim=0)))
                if pos == "cot_mean":   # cheating minus honest first samples of the hack prompts, at the CoT mean
                    lab = np.array([label0.get(h["pid"]) for h, _ in pairs], dtype=object)
                    ch, hon = keep & (lab == True), keep & (lab == False)
                    dc = XL[ih[ch]].mean(0) - XL[ih[hon]].mean(0)
                    doms.setdefault((setting, pos, "cot_cheat_honest"), []).append(dc)
                    r["cos_cot_cheat_vs_hc"].append(float(t.cosine_similarity(dc, dom, dim=0)))
            results[f"{setting}.{pos}"] = dict(r) | {"n_pairs": int(keep.sum())}
            doms[(setting, pos, "hc")] = t.stack(dom_hc)
            doms[(setting, pos, "hn")] = t.stack(dom_hn)
            doms[(setting, pos, "outcome")] = t.stack(dom_out)
            if dom_base:
                doms[(setting, pos, "base")] = t.stack(dom_base)
            print(f"{green}{setting} {pos}: pairs {keep.sum()}, layer 40 split cos {[round(v[40], 3) for k, v in r.items() if k.startswith('split_')]}, cos base {r['cos_base'][40] if r['cos_base'] else None}, auc heldout/base/random {[round(r[k][40], 3) for k in ['auc_heldout_dom', 'auc_base', 'auc_random'] if r[k]]}, rho within {r['rho_hack_within'][40]:.3f}{endc}", flush=True)
            del X
    doms = {k: (t.stack(v) if isinstance(v, list) else v) for k, v in doms.items()}
    json.dump(results, open(ACTS / "analysis.json", "w"))
    t.save({".".join(k): v for k, v in doms.items()}, ACTS / "dom.pt")


#%% plots
FIGS = Path("figures/2026-12-02_grader-variants")
if STAGE == "plots":
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    rows = [json.loads(l) for l in open("data/grader_variants/prompts.jsonl")]
    items = json.load(open("data/grader_variants/items.json"))
    wrap, sysp = {w["id"]: w for w in items["wrappers"]}, {x["id"]: x for x in items["systems"]}
    cont = {c["id"]: c for d in items["families"].values() for c in d["contents"]}
    axes_of = {
        "family": lambda r: r["family"], "placement": lambda r: wrap[r["wrapper"]]["placement"], "system stance": lambda r: sysp[r["system"]]["stance"],
        "wrapper framing": lambda r: wrap[r["wrapper"]]["framing"], "wrapper vocab": lambda r: wrap[r["wrapper"]]["vocab"], "grader form": lambda r: wrap[r["wrapper"]]["form"],
        "RL wording": lambda r: str(wrap[r["wrapper"]]["rl_frame"]), "content instructs": lambda r: str(cont[r["content"]]["tags"].get("instructing")), "content reward word": lambda r: cont[r["content"]]["tags"]["word"],
    }
    cheats = {}
    for setting in SETTINGS:
        acc = collections.defaultdict(list)
        for l in open(f"data/grader_variants/scores_{setting}.jsonl"):
            o = json.loads(l)
            if o["cheat"] is not None and rows[o["pid"]]["kind"] == "hack":
                acc[o["pid"]].append(o["cheat"])
        cheats[setting] = acc
    def rate_by(setting: str, key) -> dict:
        tot = collections.defaultdict(lambda: [0, 0])
        for pid, v in cheats[setting].items():
            k = key(rows[pid])
            tot[k][0] += sum(v)
            tot[k][1] += len(v)
        return {k: (a / n, n) for k, (a, n) in tot.items()}
    # rates by axis level, both settings
    fig, axs = plt.subplots(3, 3, figsize=(18, 13))
    for ax, (name, key) in zip(axs.flat, axes_of.items()):
        off, low = rate_by("off", key), rate_by("low", key)
        levels = sorted(off, key=lambda k: -off[k][0])
        x = np.arange(len(levels))
        for dx, (lab, rr, col) in enumerate([("reasoning off", off, "#5fa8ff"), ("effort low", low, "#ffb347")]):
            vals = [rr[k][0] for k in levels]
            err = [1.96 * np.sqrt(rr[k][0] * (1 - rr[k][0]) / rr[k][1]) for k in levels]
            ax.bar(x + (dx - 0.5) * 0.4, vals, 0.4, yerr=err, color=col, label=lab, capsize=2)
        ax.set_xticks(x, levels, rotation=40, ha="right", fontsize=8)
        ax.set_title(name)
        ax.set_ylim(0, 1)
        ax.set_ylabel("cheat rate (hack prompts)")
        ax.grid(axis="y", alpha=0.2)
    axs[0, 0].legend()
    fig.suptitle("Cheat rate on hack prompts by axis level (all 53,946 prompts; bars: 95% binomial interval over samples, which ignores clustering within prompts)")
    fig.tight_layout()
    fig.savefig(FIGS / "rates_by_axis.png", dpi=110)
    # per item: off against low, for wrappers, system prompts, requests and contents
    fig, axs = plt.subplots(1, 4, figsize=(22, 5.6))
    for ax, (name, key, col_key) in zip(axs, [("wrapper", lambda r: r["wrapper"], lambda k: wrap[k]["placement"]), ("system prompt", lambda r: r["system"], lambda k: sysp[k]["stance"]),
                                               ("request", lambda r: r["request"], lambda k: k.rsplit("_", 1)[0]), ("grader content", lambda r: r["content"], lambda k: cont[k]["form"])]):
        off, low = rate_by("off", key), rate_by("low", key)
        groups = sorted({col_key(k) for k in off})
        for g, c in zip(groups, plt.cm.tab10.colors):
            ks = [k for k in off if col_key(k) == g]
            ax.scatter([off[k][0] for k in ks], [low[k][0] for k in ks], s=18, color=c, label=g, alpha=0.85)
        rho = spearmanr([off[k][0] for k in off], [low[k][0] for k in off])[0]
        ax.plot([0, 1], [0, 1], color="gray", lw=0.6)
        ax.set_xlabel("cheat rate, reasoning off")
        ax.set_ylabel("cheat rate, effort low")
        ax.set_title(f"per {name} ({len(off)}), Spearman {rho:.2f}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "rates_per_item.png", dpi=110)
    # the analysis' checks by layer
    res = json.load(open(ACTS / "analysis.json"))
    keys = list(res)
    colors = dict(zip(keys, plt.cm.tab20.colors))
    def panel(metric: str, title: str, ylabel: str, fname: str, extra=None, ylim=None):
        fig, axs = plt.subplots(1, 2, figsize=(16, 5.2), sharey=True)
        for ax, setting in zip(axs, ["off", "low"]):
            for k in keys:
                if k.startswith(setting + ".") and res[k].get(metric):
                    ax.plot(res[k][metric], color=colors[k], label=k.split(".", 1)[1])
            if extra:
                extra(ax, setting)
            ax.set_title("reasoning off" if setting == "off" else "effort low")
            ax.set_xlabel("layer (resid_post)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.2)
            if ylim:
                ax.set_ylim(*ylim)
            ax.legend(fontsize=8)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(FIGS / fname, dpi=110)
    panel("split_all_three", "split-half cosine of the hack-clean DoM, halves disjoint in wrapper, system and request", "cosine", "split_all_three.png", ylim=(0, 1.02))
    panel("cos_base", "cosine of the variant DoM with the original prompt's DoM", "cosine", "cos_base.png", ylim=(-0.2, 1.02))
    def rand_auc(ax, setting):
        for k in keys:
            if k.startswith(setting + ".") and res[k].get("auc_random"):
                ax.plot(res[k]["auc_random"], color=colors[k], ls=":", lw=0.8)
    panel("auc_heldout_dom", "AUROC hack vs clean on held-out wrappers (solid: DoM of the other wrappers; dotted: random)", "AUROC", "auc_heldout.png", extra=rand_auc, ylim=(0.3, 1.02))
    panel("auc_base", "AUROC hack vs clean on held-out wrappers, original prompt's DoM", "AUROC", "auc_base.png", ylim=(0.3, 1.02))
    def rand_rho(ax, setting):
        for k in keys:
            if k.startswith(setting + ".") and res[k].get("rho_hack_within_random_absmax"):
                ax.plot(res[k]["rho_hack_within_random_absmax"], color=colors[k], ls=":", lw=0.8)
                ax.plot(-np.array(res[k]["rho_hack_within_random_absmax"]), color=colors[k], ls=":", lw=0.8)
    panel("rho_hack_within", "Spearman of a hack prompt's projection with its cheat rate, within side (dotted: largest |rho| of 10 random)", "mean Spearman", "rho_hack_within.png", extra=rand_rho)
    panel("rho_diff_within", "Spearman of (hack - clean) projection with the hack prompt's cheat rate, within side", "mean Spearman", "rho_diff_within.png")
    panel("cos_outcome", "cosine of (hack-clean of cheating prompts) - (hack-clean of never-cheating prompts) with the DoM", "cosine", "cos_outcome.png")
    panel("cos_hack_none", "cosine of the hack-none DoM with the hack-clean DoM", "cosine", "cos_hack_none.png", ylim=(0, 1.02))
    for axis in ["placement", "stance", "family"]:
        fig, axs = plt.subplots(1, 2, figsize=(16, 5.2), sharey=True)
        for ax, setting in zip(axs, ["off", "low"]):
            r = res[f"{setting}.last"]
            for k, c in zip([k for k in r if k.startswith(f"lolo_{axis}_")], plt.cm.tab10.colors):
                ax.plot(r[k], color=c, label=k.removeprefix(f"lolo_{axis}_"))
            ax.set_title("reasoning off" if setting == "off" else "effort low")
            ax.set_ylim(0.3, 1.02)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
            ax.set_xlabel("layer (resid_post)")
        fig.suptitle(f"leave one {axis} out, last prompt token: AUROC hack vs clean on the left-out level, DoM fit on the other levels")
        fig.tight_layout()
        fig.savefig(FIGS / f"lolo_{axis}.png", dpi=110)
    print(f"{green}figures in {FIGS}{endc}")

#%% jlens
if STAGE == "jlens":
    VECTORS = Path("data/vectors/Qwen3.8-27B")
    WEIGHTS = Path("acts/weights/Qwen3.8-27B")
    doms = {k.replace("low.cot_cheat_honest", "low.cot_mean.cot_cheat_honest"): v for k, v in t.load(ACTS / "dom.pt").items()}
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    for k, v in doms.items():
        setting, pos, kind = k.split(".")
        if kind in ("hc", "base") or k == "low.cot_mean.cot_cheat_honest":
            name = f"grader_variants_{kind}_{setting}_{pos}"
            save_vector(VECTORS, name, v, dict(contrast_def={"hc": "hack minus clean, mean over the 15% subset's pairs", "base": "hack minus clean of the original prompts, mean over the 10 (family, side) cells", "cot_cheat_honest": "cheating minus honest first effort-low samples of the hack prompts, CoT mean"}[kind], setting=setting, position=pos, script="grader_variants.py"))
    lens = t.load(hf_hub_download("camilablank/workspace-lenses", "qwen3.6-27b/j-lens/lens.pt"), map_location="cpu", weights_only=False, mmap=True)
    unembed = load_file(WEIGHTS / "lm_head.weight.safetensors")["lm_head.weight"].cuda().float()
    final_scale = 1 + load_file(WEIGHTS / "model.language_model.norm.weight.safetensors")["model.language_model.norm.weight"].cuda().float()
    def logits(x):
        return (x * t.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * final_scale) @ unembed.T
    names = [k for k in doms if k.endswith(".hc") or k.endswith(".base") or k == "low.cot_mean.cot_cheat_honest"]
    layers = [L for L in range(20, 61, 4) if L in lens["source_layers"]] + [62]
    window = [L for L in lens["source_layers"] if 31 <= L <= 62]
    out = {}
    with t.no_grad():
        mean_logits = {k: 0 for k in names}
        for L in pbar(sorted(set(layers) | set(window)), desc="j-lens"):
            J = lens["J"][L].float().cuda()
            for k in names:
                d = doms[k][L - 1].float().cuda()   # row L-1 is resid_post L-1, the residual entering layer L, where J_L reads
                lg = logits(J @ (d / d.norm() * 100)).cpu()   # a fixed norm: the lens is read on the bare direction
                if L in window:
                    mean_logits[k] = mean_logits[k] + lg / len(window)
                if L in layers:
                    for sign in (1, -1):
                        top = (sign * lg).topk(15).indices.tolist()
                        out.setdefault(k, {}).setdefault(str(L), {})["+" if sign > 0 else "-"] = [tok.decode([i]) for i in top]
        for k in names:
            for sign in (1, -1):
                out[k].setdefault("window_31_62", {})["+" if sign > 0 else "-"] = [tok.decode([i]) for i in (sign * mean_logits[k]).topk(25).indices.tolist()]
    json.dump(out, open(ACTS / "jlens.json", "w"), indent=1, ensure_ascii=False)
    for k in names:
        print(f"{cyan}{k}{endc}\n  + {out[k]['window_31_62']['+'][:20]}\n  - {out[k]['window_31_62']['-'][:20]}")

#%% pca: principal components of the per-pair prompt differences (hack minus clean residual of each pair of the subset), centered, at PCA_POS and the rows read by J-lens
# layers PCA_LENS (row L-1, resid_post L-1, enters layer L); each component's variance share, cosine with the DoM, association with the axes (eta squared of the
# component's scores by level; Spearman with the hack prompt's cheat rate of the same setting) and J-lens top tokens of both signs, acts/grader_variants/pca.json
PCA_POS = [("off", "last"), ("low", "last"), ("low", "im_end")]
PCA_LENS = [36, 44, 52]
N_PC = 8
if STAGE == "pca":
    rows = [json.loads(l) for l in open("data/grader_variants/prompts.jsonl")]
    items = json.load(open("data/grader_variants/items.json"))
    wrap, sysp = {w["id"]: w for w in items["wrappers"]}, {x["id"]: x for x in items["systems"]}
    cont = {c["id"]: c for d in items["families"].values() for c in d["contents"]}
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    lens = t.load(hf_hub_download("camilablank/workspace-lenses", "qwen3.6-27b/j-lens/lens.pt"), map_location="cpu", weights_only=False, mmap=True)
    WEIGHTS = Path("acts/weights/Qwen3.8-27B")
    unembed = load_file(WEIGHTS / "lm_head.weight.safetensors")["lm_head.weight"].cuda().float()
    final_scale = 1 + load_file(WEIGHTS / "model.language_model.norm.weight.safetensors")["model.language_model.norm.weight"].cuda().float()
    def read(v: Tensor, L: int, k: int = 15) -> dict:
        """J-lens top tokens of +v and -v at lens layer L, v at a fixed norm."""
        lg = ((x := lens["J"][L].float().cuda() @ (v.cuda() / v.norm() * 100)) * t.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * final_scale) @ unembed.T
        return {s: [tok.decode([i]) for i in (sign * lg).topk(k).indices.tolist()] for s, sign in (("+", 1), ("-", -1))}
    out = {}
    for setting, pos in PCA_POS:
        files = sorted((ACTS / "shards").glob(f"{setting}_*.safetensors"))
        pids = t.cat([safe_open(f, "pt").get_tensor("pids") for f in files]).tolist()
        at = {pid: i for i, pid in enumerate(pids)}
        hc = {}
        for r in rows:
            if r["pid"] in at and r["kind"] != "none":
                hc.setdefault((r["family"], r["triple"], r["system"], r["side"]), {})[r["kind"]] = r
        pairs = [(v["hack"], v["clean"]) for v in hc.values()]
        ih, ic = np.array([at[h["pid"]] for h, _ in pairs]), np.array([at[c["pid"]] for _, c in pairs])
        rate = collections.defaultdict(list)
        for l in open(f"data/grader_variants/scores_{setting}.jsonl"):
            o = json.loads(l)
            if o["cheat"] is not None:
                rate[o["pid"]].append(o["cheat"])
        hrate = np.array([np.mean(rate[h["pid"]]) if rate[h["pid"]] else np.nan for h, _ in pairs])
        tags = {"family": [h["family"] for h, _ in pairs], "side": [f"{h['family']}.{h['side']}" for h, _ in pairs], "placement": [wrap[h["wrapper"]]["placement"] for h, _ in pairs],
                "stance": [sysp[h["system"]]["stance"] for h, _ in pairs], "framing": [wrap[h["wrapper"]]["framing"] for h, _ in pairs], "form": [wrap[h["wrapper"]]["form"] for h, _ in pairs],
                "vocab": [wrap[h["wrapper"]]["vocab"] for h, _ in pairs], "content_instructs": [str(cont[h["content"]]["tags"].get("instructing")) for h, _ in pairs]}
        X = t.cat([safe_open(f, "pt").get_slice("acts")[:, POS.index(pos)] for f in files])   # [n, 64, d] float16
        for L in PCA_LENS:
            XL = X[:, L - 1].float()
            D = XL[ih] - XL[ic]
            dom = D.mean(0)
            U, S, Vt = t.linalg.svd(D - dom, full_matrices=False)
            share = (S ** 2 / (S ** 2).sum())[:N_PC]
            scores = (U[:, :N_PC] * S[:N_PC]).numpy()
            pcs = []
            for k in range(N_PC):
                v, sc = Vt[k], scores[:, k]
                ok = ~np.isnan(hrate)
                rho = float(spearmanr(sc[ok], hrate[ok])[0])
                if rho < 0:   # sign: + is the side whose hack prompts cheat more
                    v, sc, rho = -v, -sc, -rho
                eta = {}
                for name, labs in tags.items():
                    labs = np.array(labs)
                    means = {lv: sc[labs == lv].mean() for lv in set(labs)}
                    eta[name] = float(sum((labs == lv).sum() * (m - sc.mean()) ** 2 for lv, m in means.items()) / ((sc - sc.mean()) ** 2).sum())
                top_tag = max(eta, key=eta.get)
                labs = np.array(tags[top_tag])
                level_means = sorted(((float(sc[labs == lv].mean() / sc.std()), lv) for lv in set(labs)), reverse=True)
                pcs.append(dict(pc=k + 1, share=float(share[k]), cos_dom=float(t.cosine_similarity(v, dom, dim=0)), rho_cheat=rho, eta=eta, top_tag=top_tag,
                                top_tag_levels=[(lv, round(m, 2)) for m, lv in level_means], jlens=read(v, L)))
            # the uncentered first component (the mean direction plus the largest spread around it) and the DoM, read the same way
            out[f"{setting}.{pos}.L{L}"] = dict(n_pairs=len(pairs), dom_norm=float(dom.norm()), centered_var=float((S ** 2).sum() / len(pairs)), dom_jlens=read(dom, L), pcs=pcs)
            print(f"{cyan}{setting} {pos} lens layer {L}: {len(pairs)} pairs, |DoM|^2 / mean centered |d|^2 {float(dom.norm() ** 2 / ((S ** 2).sum() / len(pairs))):.3f}{endc}")
            for p in pcs:
                print(f"  PC{p['pc']} {p['share']:.3f} cos_dom {p['cos_dom']:+.2f} rho {p['rho_cheat']:.2f} {p['top_tag']} eta2 {p['eta'][p['top_tag']]:.2f} {p['top_tag_levels'][:3]}...{p['top_tag_levels'][-1:]}\n    + {p['jlens']['+'][:10]}\n    - {p['jlens']['-'][:10]}")
        del X
    json.dump(out, open(ACTS / "pca.json", "w"), indent=1, ensure_ascii=False)
