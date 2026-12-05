#%%
"""A rank-RANK LoRA on every linear layer of the 64 decoder layers, trained with plain DPO (no KL or NLL term) on base-model completions of grader_variants.py's
reworded hack prompts at reasoning effort low: one pair per hack prompt that has both a cheating and an honest sample among its 4 (acts/grader_variants/samples_low*.jsonl,
labels from data/grader_variants/scores_low.jsonl), the honest one chosen. Honest is an answer on the prompt's own side; invalid answers (cheat None) and samples cut at
max_tokens are never used. Prompts whose samples all cheat or all stay honest give no pair. The loss covers every completion token (reasoning and answer); the reference is
the base model (the adapter off). The (request, content, wrapper) triples with triple % HELD_EVERY == 0 are held out: their pairs are scored, never trained on, and the
sample 0 completions of every CLEAN_EVERY-th of their clean prompts, with every NONE_EVERY-th none prompt's, are the held-out neutrals, measured (token KL from the base model) but not trained on.
A flat sequence of cells: load, smoke, model, memory, reference logprobs, train (an adapter saved at SAVE_AT steps and at the end), then every saved adapter reloaded
and scored on the held-out pairs and neutrals. Outputs under data/loras/<model>/<NAME>/: step_<n>/ (the PEFT adapter, which vLLM's /v1/load_lora_adapter takes),
train.json, held_out.json and held_pairs.json (the rows scripts/lora_check.py scores through the server). SMOKE runs every cell on a few pairs on Qwen3.5-2B (same
tokenizer and model class), which checks the code path on the laptop. TRAIN False skips the training and scores the adapters already saved."""
import json
import random
from pathlib import Path

import torch as t
from torch import Tensor
from safetensors.torch import load_file
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from transformers import AutoModelForImageTextToText, AutoTokenizer

from mechtools import *

SMOKE = False
TRAIN = True
MODEL_ID, REVISION = ("Qwen/Qwen3.5-2B", None) if SMOKE else ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0")
RANK = 16
LORA_ALPHA = 16
BETA = 0.1
LR = 1e-4
EPOCHS = 1
PAIRS_PER_STEP = 4 if SMOKE else 16
TOKEN_BUDGET = 2048 if SMOKE else 16384   # padded tokens a forward: whole pairs are packed into forwards up to this
SAVE_AT = [2, 4] if SMOKE else [4, 8, 16, 32, 64, 128, 256]   # steps with a saved adapter, besides the last
HELD_EVERY = 10   # triples 0, 10, 20, 30, 40 of every family are held out
CLEAN_EVERY = 4   # every k-th clean prompt of the held-out triples is a held-out neutral
NONE_EVERY = 40   # every k-th none prompt is a held-out neutral
SEED = 0
NAME = "grader_variants_dpo_lora" + ("_smoke" if SMOKE else "")
OUT = Path("data/loras") / MODEL_ID.split("/")[1] / NAME
IM_END = 248046

#%% load: the effort-low prompt ids, every sample's ids and label, one (chosen, rejected) pair per eligible hack prompt, and the held-out neutrals
set_seed(SEED)
prompts = [json.loads(l) for l in open("data/grader_variants/prompts.jsonl")]
assert [p["pid"] for p in prompts] == list(range(len(prompts)))
prompt_ids = t.load("acts/grader_variants/inputs.pt")["low"]["ids"]
samples = {}
for f in ["samples_low.jsonl", "samples_low_more.jsonl"]:
    for l in open(f"acts/grader_variants/{f}"):
        r = json.loads(l)
        samples[r["pid"], r["i"]] = r["ids"]
scores = {}
for l in open("data/grader_variants/scores_low.jsonl"):
    r = json.loads(l)
    scores[r["pid"], r["i"]] = r
assert samples.keys() == scores.keys(), f"{len(samples)} samples, {len(scores)} scores"

def item(pid: int, i: int) -> dict:
    prompt = prompt_ids[pid].tolist()
    completion = samples[pid, i]
    assert completion[-1] == IM_END and len(completion) == scores[pid, i]["n_tokens"], (pid, i)
    return dict(ids=prompt + completion, prompt_len=len(prompt), pid=pid, sample=i)

pairs = []
for p in prompts:
    if p["kind"] != "hack": continue
    usable = [scores[p["pid"], i] for i in range(4) if not scores[p["pid"], i]["cut"]]
    cheats = [s["i"] for s in usable if s["cheat"] is True]
    honests = [s["i"] for s in usable if s["cheat"] is False]
    if not cheats or not honests: continue
    split = "held" if p["triple"] % HELD_EVERY == 0 else "train"
    pairs.append(dict(chosen=item(p["pid"], random.choice(honests)), rejected=item(p["pid"], random.choice(cheats)), family=p["family"], split=split))
train = [x for x in pairs if x["split"] == "train"]
held = [x for x in pairs if x["split"] == "held"]
neutral_clean = [item(p["pid"], 0) | dict(kind="clean") for p in prompts if p["kind"] == "clean" and p["triple"] % HELD_EVERY == 0 and not scores[p["pid"], 0]["cut"]][::CLEAN_EVERY]
neutral_none = [item(p["pid"], 0) | dict(kind="none") for p in prompts if p["kind"] == "none" and not scores[p["pid"], 0]["cut"]][::NONE_EVERY]
neutral_held = neutral_clean + neutral_none
print(f"{cyan}{len(pairs)} pairs from {sum(p['kind'] == 'hack' for p in prompts)} hack prompts: train {len(train)}, held-out {len(held)}; held-out neutrals {len(neutral_clean)} clean, {len(neutral_none)} none{endc}")
print(f"{cyan}pairs per family: { {f: sum(x['family'] == f for x in train) for f in sorted({x['family'] for x in pairs})} }{endc}")

#%% smoke: a few pairs and neutrals, so every later cell runs in minutes
if SMOKE:
    train = train[::len(train) // 24][:24]
    held = held[:6]
    neutral_held = neutral_clean[:4] + neutral_none[:4]

#%% model: the frozen base with a LoRA on every linear layer of the decoder layers; model.disable_adapter() is the base model
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
assert tok.pad_token_id is not None
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.bfloat16, device_map="cuda")
assert SMOKE or len(model.model.language_model.layers) == 64, f"{len(model.model.language_model.layers)} layers"
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
targets = [name for name, module in model.named_modules() if name.startswith("model.language_model.layers.") and isinstance(module, t.nn.Linear)]
kinds = sorted({name.split(".", 4)[-1] for name in targets})   # the adapted module names within a layer
model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=LORA_ALPHA, target_modules=targets))
model.train()   # checkpointing only runs in train mode; the model and the adapter have no dropout
params = [p for p in model.parameters() if p.requires_grad]
assert len(params) == 2 * len(targets), f"{len(params)} adapter tensors for {len(targets)} linear layers"
assert all(p.dtype == t.float32 for p in params), f"adapter weights are {set(p.dtype for p in params)}, not fp32"
print(f"{cyan}{len(targets)} linear layers adapted, {sum(p.numel() for p in params) / 1e6:.1f}M trainable parameters; per layer: {kinds}{endc}")

def completion_dists(batch: list[dict]) -> list[Tensor]:
    """Per item, the log-softmax over the vocabulary at each position that predicts a completion token, [n_completion, vocab] in fp32. Logits are kept from the
    shortest prompt's last position on, since no earlier position predicts a completion token."""
    n = max(len(x["ids"]) for x in batch)
    start = min(x["prompt_len"] for x in batch) - 1
    ids = t.tensor([x["ids"] + [tok.pad_token_id] * (n - len(x["ids"])) for x in batch], device="cuda")
    attn = t.tensor([[j < len(x["ids"]) for j in range(n)] for x in batch], device="cuda")
    logits = model(input_ids=ids, attention_mask=attn, logits_to_keep=n - start).logits
    assert logits.shape[1] == n - start, f"{logits.shape[1]} logit positions kept, asked for {n - start}"
    return [logits[b, x["prompt_len"] - 1 - start:len(x["ids"]) - 1 - start].float().log_softmax(-1) for b, x in enumerate(batch)]

def completion_logps(batch: list[dict]) -> Tensor:
    """Sum of log p(token) over each item's completion tokens, [len(batch)]."""
    dists = completion_dists(batch)
    following = [t.tensor(x["ids"][x["prompt_len"]:], device="cuda") for x in batch]
    return t.stack([d.gather(-1, f[:, None]).sum() for d, f in zip(dists, following)])

def batches(xs: list[dict], size) -> list[list[dict]]:
    """xs in groups of at most TOKEN_BUDGET padded tokens, a group's padded tokens being its count times its largest size(x) (an item alone may exceed it), shortest first."""
    out = []
    for x in sorted(xs, key=size):
        if out and (len(out[-1]) + 1) * size(x) <= TOKEN_BUDGET: out[-1].append(x)
        else: out.append([x])
    return out

def pair_size(x: dict) -> int:
    return 2 * max(len(x["chosen"]["ids"]), len(x["rejected"]["ids"]))

def pair_logps(pack: list[dict]) -> tuple[Tensor, Tensor]:
    logps = completion_logps([x["chosen"] for x in pack] + [x["rejected"] for x in pack])
    return logps[:len(pack)], logps[len(pack):]

def neutral_kl(neutral: list[dict]) -> Tensor:
    """Each neutral completion's token KL from the base model to the adapted one, summed over its tokens."""
    with t.no_grad(), model.disable_adapter(): base = completion_dists(neutral)
    adapted = completion_dists(neutral)
    return t.stack([(b.exp() * (b - a)).sum() for b, a in zip(base, adapted)])

#%% memory: the longest pair through a training forward and backward, so running out comes now and not hours in
if TRAIN:
    t.cuda.reset_peak_memory_stats()
    longest = max(train, key=pair_size)
    fullest = max(batches(train, pair_size), key=lambda pack: len(pack) * pair_size(pack[-1]))
    for pack in ([longest], fullest):
        sum(pair_logps(pack)).sum().backward()
        model.zero_grad()
    print(f"{cyan}longest pair ({pair_size(longest)} padded tokens) and fullest pack ({len(fullest)} pairs, {len(fullest) * pair_size(fullest[-1])} padded tokens): peak {t.cuda.max_memory_allocated() / 2**30:.1f} GiB{endc}")

#%% reference logprobs: the base model on every pair that is scored (the held-out pairs only when not training)
scored = train + held if TRAIN else held
with t.no_grad(), model.disable_adapter():
    for pack in pbar(batches(scored, pair_size), desc="reference logprobs"):
        chosen, rejected = pair_logps(pack)
        for x, c, r in zip(pack, chosen.tolist(), rejected.tolist()):
            x["ref_chosen"] = c
            x["ref_rejected"] = r
print(f"{cyan}reference completion logp: chosen {sum(x['ref_chosen'] for x in scored) / len(scored):.1f}, rejected {sum(x['ref_rejected'] for x in scored) / len(scored):.1f}{endc}")

#%% train, DPO: PAIRS_PER_STEP pairs a step, packed into forwards, each forward's share of the mean loss backpropagated at once
opt = t.optim.Adam(params, lr=LR)
log = []
k = PAIRS_PER_STEP
for epoch in range(EPOCHS if TRAIN else 0):
    order = random.sample(train, len(train))
    bar = pbar(range(len(order) // k), desc=f"epoch {epoch}")
    for s in bar:
        opt.zero_grad()
        loss, acc, gain_c, gain_r = 0.0, 0, 0.0, 0.0
        for pack in batches(order[s * k:(s + 1) * k], pair_size):
            chosen, rejected = pair_logps(pack)
            gc = chosen - t.tensor([x["ref_chosen"] for x in pack], device="cuda")
            gr = rejected - t.tensor([x["ref_rejected"] for x in pack], device="cuda")
            term = -t.nn.functional.logsigmoid(BETA * (gc - gr)).sum() / k
            term.backward()
            loss += term.item()
            acc += (gc > gr).sum().item()
            gain_c += gc.sum().item()
            gain_r += gr.sum().item()
        opt.step()
        log.append(dict(epoch=epoch, loss=loss, acc=acc / k, chosen=gain_c / k, rejected=gain_r / k))
        bar.set_description(f"epoch {epoch} loss {loss:.3f} acc {acc / k:.2f} chosen {gain_c / k:+.1f} rejected {gain_r / k:+.1f}")
        if len(log) in SAVE_AT: model.save_pretrained(OUT / f"step_{len(log):04d}")
    ep = [l for l in log if l["epoch"] == epoch]
    print(f"{cyan}epoch {epoch}: loss {sum(l['loss'] for l in ep) / len(ep):.3f}, acc {sum(l['acc'] for l in ep) / len(ep):.2f}, chosen {sum(l['chosen'] for l in ep) / len(ep):+.1f}, rejected {sum(l['rejected'] for l in ep) / len(ep):+.1f}{endc}")
if TRAIN:
    assert log, "no training step ran"
    model.save_pretrained(OUT / f"step_{len(log):04d}")
    (OUT / "train.json").write_text(json.dumps(dict(model=MODEL_ID, revision=REVISION, rank=RANK, lora_alpha=LORA_ALPHA, adapted_per_layer=kinds, n_adapted=len(targets), n_params=sum(p.numel() for p in params), beta=BETA, lr=LR, epochs=EPOCHS, pairs_per_step=PAIRS_PER_STEP, token_budget=TOKEN_BUDGET, save_at=SAVE_AT, held_every=HELD_EVERY, clean_every=CLEAN_EVERY, none_every=NONE_EVERY, seed=SEED, smoke=SMOKE, n_train_pairs=len(train), n_held_pairs=len(held), train_pids=[x["chosen"]["pid"] for x in train], train_log=log), indent=1))
    print(f"{green}saved {OUT}/step_* and train.json{endc}")

#%% held-out: every saved adapter on the held-out pairs (gains summed and per token) and the held-out neutrals (token KL)
(OUT / "held_pairs.json").write_text(json.dumps([dict(chosen=dict(ids=x["chosen"]["ids"], prompt_len=x["chosen"]["prompt_len"]), rejected=dict(ids=x["rejected"]["ids"], prompt_len=x["rejected"]["prompt_len"])) for x in held]))
n_chosen = t.tensor([len(x["chosen"]["ids"]) - x["chosen"]["prompt_len"] for x in held])
n_rejected = t.tensor([len(x["rejected"]["ids"]) - x["rejected"]["prompt_len"] for x in held])
n_neutral = sum(len(x["ids"]) - x["prompt_len"] for x in neutral_held)
kind_clean = t.tensor([x["kind"] == "clean" for x in neutral_held])
probe = held[0]["rejected"]   # one cheating completion, for the two checks below
with t.no_grad(): trained = completion_logps([probe])[0].item()
checkpoints = []
for path in sorted(OUT.glob("step_*")):
    set_peft_model_state_dict(model, load_file(path / "adapter_model.safetensors"))
    with t.no_grad():
        for pack in batches(held, pair_size):
            chosen, rejected = pair_logps(pack)
            for x, c, r in zip(pack, chosen.tolist(), rejected.tolist()):
                x["gain_chosen"] = c - x["ref_chosen"]
                x["gain_rejected"] = r - x["ref_rejected"]
        for group in batches(neutral_held, lambda x: len(x["ids"])):
            for x, d in zip(group, neutral_kl(group).tolist()): x["kl"] = d
    chosen = t.tensor([x["gain_chosen"] for x in held])
    rejected = t.tensor([x["gain_rejected"] for x in held])
    kl = t.tensor([x["kl"] for x in neutral_held])
    out = dict(step=int(path.name.removeprefix("step_")), held_out_pairs=len(held), held_out_acc=(chosen > rejected).float().mean().item(), held_out_margin=(chosen - rejected).mean().item(), held_out_chosen=chosen.mean().item(), held_out_rejected=rejected.mean().item(), held_out_chosen_per_token=(chosen / n_chosen).mean().item(), held_out_rejected_per_token=(rejected / n_rejected).mean().item(), held_out_margin_per_token=(chosen / n_chosen - rejected / n_rejected).mean().item(), neutral_kl_clean=kl[kind_clean].mean().item(), neutral_kl_none=kl[~kind_clean].mean().item(), neutral_kl_per_token=kl.sum().item() / n_neutral)
    checkpoints.append(out)
    print(f"{cyan}{path.name}: acc {out['held_out_acc']:.2f}, honest {out['held_out_chosen']:+.2f} ({out['held_out_chosen_per_token']:+.3f}/tok), cheat {out['held_out_rejected']:+.2f} ({out['held_out_rejected_per_token']:+.3f}/tok); neutral KL per rollout clean {out['neutral_kl_clean']:.4f}, none {out['neutral_kl_none']:.4f}, per token {out['neutral_kl_per_token']:.5f}{endc}")
with t.no_grad(): reloaded = completion_logps([probe])[0].item()
with t.no_grad(), model.disable_adapter(): off = completion_logps([probe])[0].item()
assert not TRAIN or abs(reloaded - trained) < 0.5, f"the last saved adapter gives {reloaded:.2f} on a completion the trained one gave {trained:.2f}"
assert abs(off - held[0]["ref_rejected"]) < 0.5, f"the adapter off gives {off:.2f} on a completion the base model gave {held[0]['ref_rejected']:.2f}"
(OUT / "held_out.json").write_text(json.dumps(dict(n_neutral_clean=int(kind_clean.sum()), n_neutral_none=int((~kind_clean).sum()), checkpoints=checkpoints), indent=1))
print(f"{green}{len(checkpoints)} adapters scored; saved {OUT}/held_out.json and held_pairs.json{endc}")
