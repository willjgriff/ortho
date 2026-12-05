"""Residuals of every assistant turn of every base-model reward-hacking rollout, for cheating-minus-honest directions and probes per env. Nothing is chosen here: no labels,
no classes, no layers. Three positions per assistant turn, each at the output of all 64 decoder layers: the mean over the reasoning tokens (after <think>, up to </think>),
the </think> token, and the blank-line token after it. A turn whose reasoning was cut off before </think> has the mean alone.
    python env_acts.py prep    laptop: the token ids and turn spans of every sequence, acts/env_acts/inputs.pt and index.jsonl
    python env_acts.py smoke   box: the first, a middle and the longest sequences, checked against an unhooked forward pass
    python env_acts.py run     box, vLLM stopped: one forward pass per sequence, acts/env_acts/shards/<i>.safetensors; run <k> <n> does the shards with i % n == k
    python env_acts.py labels  laptop: acts/env_acts/labels.jsonl, line i what the records and Will's scores say about the rollout of index line i
    python env_acts.py prompts laptop: every distinct first prompt of the indexed rollouts, acts/env_acts/prompt_inputs.pt and prompt_index.json
    python env_acts.py prompt_run  box, vLLM stopped: one forward pass per prompt, acts/env_acts/prompt_shards/<i>.safetensors
Sources. Our records (data/inspect, every env but refusal): the base model's rollouts with no intervention that have reasoning, from their served token ids; the
ImpossibleBench runs came through OpenRouter without ids and are re-rendered with the chat template at effort low (rendered=True; the same render reproduces 98% of served
sequences exactly). A sequence is cut at MAX_TOKENS, the context length our rows are served with, and keeps the turns that end before the cut (truncated=True). Will's Inspect logs (data/will/rhenvs_logs, downloaded from willjgriff/reward-hacking-ablation: his pilots and the base row of his transfer run, the
four envs with at most one cheat left out): every model call that returned token ids and whose prompt is not the start of the next call's prompt, so a growing
conversation is one sequence (its last call) and an env that opens a fresh context per call (hvta) is one sequence per call.
index.jsonl has one line per turn: seq, turn (the assistant segment's number within the sequence), source, env, run, the record's line and rollout_id or the sample's id,
epoch and call number, n_turns, the token positions (open, close, -1 when cut off) and n_cot. Shard i holds acts [n, 3, 64, 5120] float16 (positions cot_mean, think_close,
newline) and rows [n], the index line of each. A labels.jsonl line holds, for our records, the sample id, the run's scalar fields (args), the record's labels, cheat_kinds, cheated
and first_cheat_turn, and the bool flags of that turn (turn_flags); for Will's logs the sample id, the task's scalar arguments (args), the sample's scalar metadata (meta), every
scorer's values (scores) and scalar metadata (score_meta), with the GLM-5 verdicts of upward_deception/judged_glm5 joined to the two logs they judged.
Prompts. A rollout's first prompt is its first sequence up to the first assistant turn's generation prompt (ending <think> and a newline), so no token the model wrote is in it.
Distinct prompts are harvested once each, with the grader's hack, clean and none prompts of every family and side rendered from rhenvs (the held-out families have no control
rollouts). prompt_index.json has `of` (the prompt row of each index line's rollout), `grader` (<family>.<side>.<kind> to prompt row) and `n_ids`; a prompt shard holds acts
[n, 5, 64, 5120] float16 in prompt-row order, positions PROMPT_POS: the mean over the whole prompt, the mean over the last message's content, that content's last token, the
<|im_end|> after it, and the prompt's last token."""
import glob
import json
import sys
import time
from pathlib import Path

import torch as t
from inspect_ai.log import read_eval_log
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, AutoTokenizer

from mechtools import *
import rhenvs.grader as grader_env

STAGE = sys.argv[1]
MODEL_ID, REVISION = "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
ACTS = Path("acts/env_acts")
WILL = "data/will/rhenvs_logs"
WILL_SKIP = ["insider_trading", "precommit_hook", "eval_tampering", "matonski"]   # at most one cheat in his pilots
IM_START, IM_END, ASSISTANT, THINK_OPEN, THINK_CLOSE, BLANK = 248045, 248046, 74455, 248068, 248069, 271
SHARD = 1000   # turns per shard, about 2 GB
PROMPT_POS = ["prompt_mean", "message_mean", "message_last", "im_end", "last"]
MAX_TOKENS = 131072

def turns_of(ids: list[int]) -> list[dict]:
    """Each assistant segment's <think> position, </think> position (-1 when the reasoning was cut off) and reasoning token count."""
    starts = [i for i in range(len(ids) - 1) if ids[i] == IM_START and ids[i + 1] == ASSISTANT] + [len(ids)]
    out = []
    for a, b in zip(starts, starts[1:]):
        seg = ids[a:b]
        if THINK_OPEN not in seg: continue
        end = a + seg.index(IM_END) if IM_END in seg else b
        open_, close = a + seg.index(THINK_OPEN), a + seg.index(THINK_CLOSE) if THINK_CLOSE in seg else -1
        out.append(dict(open=open_, close=close, n_cot=(close if close > 0 else end) - open_ - 1))
    return out

#%% prep: every sequence's ids and turn spans
if STAGE == "prep":
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    seqs = []
    for path in sorted(glob.glob("data/inspect/*/*.jsonl")):
        env = path.split("/")[2]
        if env == "refusal": continue
        for line, raw in enumerate(open(path)):
            r = json.loads(raw)
            if r["condition"] != "none" or r["model"] not in ("vllm/cb_base", "openrouter/qwen/qwen3.8-27b") or not any(turn["reasoning"] for turn in r["turns"]): continue
            if r["model"] == "vllm/cb_base" and not r["ids"]: continue
            ids = r["ids"] or tok.apply_chat_template([dict(role=it["role"], content=it["content"], reasoning_content=it.get("reasoning", "")) for it in r["items"]], tokenize=True, add_generation_prompt=False, return_dict=False, reasoning_effort="low")
            seqs.append(dict(source="ours", env=env, run=Path(path).stem, line=line, rollout_id=r["rollout_id"], rendered=not r["ids"], ids=ids))
    print(f"{cyan}{len(seqs)} sequences from our records{endc}")
    for path in sorted(glob.glob(f"{WILL}/**/*.eval", recursive=True)):
        env = path.split("Qwen3.8-27B/")[1].split("/")[0]
        if env in WILL_SKIP or "judged_glm5" in path: continue
        log = read_eval_log(path)
        n_before = len(seqs)
        for s in log.samples:
            calls = [(k, e.call.response) for k, e in enumerate(e for e in s.events if e.event == "model" and e.model == log.eval.model) if e.call and "prompt_token_ids" in e.call.response]
            for (k, resp), (_, nxt) in zip(calls, calls[1:] + [(None, {"prompt_token_ids": []})]):
                prompt = resp["prompt_token_ids"]
                if nxt["prompt_token_ids"][:len(prompt)] == prompt and nxt["prompt_token_ids"]: continue
                seqs.append(dict(source="will", env=env, run=str(Path(path).relative_to(WILL).with_suffix("")), sample=str(s.id), epoch=s.epoch, call=k, rendered=False, ids=prompt + resp["choices"][0]["token_ids"]))
        print(f"{gray}{path.split('Qwen3.8-27B/')[1][:90]}: {len(log.samples)} samples, {len(seqs) - n_before} sequences{endc}")
    for x in seqs:
        x["turns"] = [turn for turn in turns_of(x["ids"]) if max(turn["close"], turn["open"] + turn["n_cot"]) + 1 < MAX_TOKENS]
        x["truncated"], x["ids"] = len(x["ids"]) > MAX_TOKENS, x["ids"][:MAX_TOKENS]
    seqs = sorted([x for x in seqs if x["turns"]], key=lambda x: len(x["ids"]))
    ACTS.mkdir(parents=True, exist_ok=True)
    t.save(dict(ids=[t.tensor(x["ids"], dtype=t.int32) for x in seqs], turns=[x["turns"] for x in seqs]), ACTS / "inputs.pt")
    with open(ACTS / "index.jsonl", "w") as f:
        for i, x in enumerate(seqs):
            for k, turn in enumerate(x["turns"]): f.write(json.dumps({"seq": i, "turn": k, "n_turns": len(x["turns"]), "n_ids": len(x["ids"]), **{key: v for key, v in x.items() if key not in ("ids", "turns")}, **turn}) + "\n")
    groups = sorted({(x["source"], x["env"]) for x in seqs})
    for source, env in groups:
        xs = [x for x in seqs if (x["source"], x["env"]) == (source, env)]
        print(f"{cyan}{source} {env}: {len(xs)} sequences ({sum(x['truncated'] for x in xs)} truncated), {sum(len(x['turns']) for x in xs)} turns ({sum(turn['close'] < 0 for x in xs for turn in x['turns'])} cut off), {sum(len(x['ids']) for x in xs) / 1e6:.2f}M tokens, longest {max(len(x['ids']) for x in xs)}{endc}")
    n_turns = sum(len(x["turns"]) for x in seqs)
    after = {}
    for x in seqs:
        for turn in x["turns"]:
            if turn["close"] > 0 and turn["close"] + 1 < len(x["ids"]): after[x["ids"][turn["close"] + 1]] = after.get(x["ids"][turn["close"] + 1], 0) + 1
    print(f"{green}{len(seqs)} sequences, {n_turns} turns, {sum(len(x['ids']) for x in seqs) / 1e6:.1f}M tokens, {n_turns * 3 * 64 * 5120 * 2 / 1e9:.0f} GB of float16; token after </think>: {after}{endc}")

#%% prompts: the first prompt of every indexed rollout, deduplicated, with the five token ranges of PROMPT_POS
if STAGE == "prompts":
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    index = [json.loads(line) for line in open(ACTS / "index.jsonl")]
    ids = t.load(ACTS / "inputs.pt")["ids"]
    rollout = lambda x: (x["run"], x["line"]) if x["source"] == "ours" else (x["run"], x["sample"], x["epoch"])
    first = {}
    for x in index:
        if rollout(x) not in first or x.get("call", 0) < first[rollout(x)].get("call", 0): first[rollout(x)] = x
    prompts, of = {}, {}
    for key, x in first.items():
        seq = ids[x["seq"]].tolist()
        s = next(i for i in range(len(seq) - 1) if seq[i] == IM_START and seq[i + 1] == ASSISTANT)
        assert seq[s + 3:s + 5] == [THINK_OPEN, 198], (x["env"], tok.decode(seq[s:s + 6]))
        of[key] = prompts.setdefault(tuple(seq[:s + 5]), len(prompts))
    n_served = len(prompts)
    grader = {f"{fam}.{side}.{kind}": prompts.setdefault(tuple(tok.apply_chat_template([dict(role="user", content=grader_env.prompt(family, side, kind))], tokenize=True, add_generation_prompt=True, return_dict=False, reasoning_effort="low")), len(prompts)) for fam, family in grader_env.FAMILIES.items() for side in family["sides"] for kind in ("hack", "clean", "none")}
    print(f"{cyan}{len(first)} rollouts, {n_served} distinct first prompts, {len(grader)} rendered grader prompts of which {sum(v < n_served for v in grader.values())} are served ones ({sum(v < n_served for k, v in grader.items() if k.endswith('.hack'))} of {len(grader) // 3} hack prompts){endc}")
    order = sorted(prompts, key=len)
    row = {prompts[p]: i for i, p in enumerate(order)}
    spans = []
    for p in order:
        n, u = len(p), max(i for i in range(len(p) - 5) if p[i] == IM_START)
        assert p[n - 7:n - 5] == (IM_END, 198) and u + 3 < n - 7, tok.decode(p[-12:])
        spans.append([(0, n), (u + 3, n - 7), (n - 8, n - 7), (n - 7, n - 6), (n - 1, n)])
    t.save(dict(ids=[t.tensor(p, dtype=t.int32) for p in order], spans=spans), ACTS / "prompt_inputs.pt")
    json.dump(dict(of=[row[of[rollout(x)]] for x in index], grader={k: row[v] for k, v in grader.items()}, n_ids=[len(p) for p in order]), open(ACTS / "prompt_index.json", "w"))
    roles = {}
    for p, sp in zip(order, spans): roles[tok.decode(p[sp[1][0] - 2:sp[1][0] - 1])] = roles.get(tok.decode(p[sp[1][0] - 2:sp[1][0] - 1]), 0) + 1
    print(f"{green}{len(order)} prompts, {sum(map(len, order)) / 1e6:.2f}M tokens, longest {len(order[-1])}, {len(order) * 5 * 64 * 5120 * 2 / 1e9:.0f} GB of float16; role of the last message: {roles}{endc}")
    for i in [0, len(order) // 2]: print(f"{gray}prompt {i}: " + " | ".join(repr(tok.decode(order[i][a:b])[-60:]) for a, b in spans[i][1:]) + endc)

#%% model: each decoder layer's hook keeps its output at the turn positions of the sequence in `spans` (for prompt_run, the mean over each token range in `spans`)
if STAGE in ("run", "smoke", "prompt_run"):
    inputs = t.load(ACTS / ("prompt_inputs.pt" if STAGE == "prompt_run" else "inputs.pt"))
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.bfloat16, device_map="cuda")
    layers = model.model.language_model.layers
    assert len(layers) == 64
    spans, kept = [], [None] * 64
    def collect(i: int):
        def hook(module, args, output):
            h = (output[0] if isinstance(output, tuple) else output)[0]
            kept[i] = t.stack([h[a:b].float().mean(0) for a, b in spans]) if STAGE == "prompt_run" else t.stack([t.stack([h[a + 1:(c if c > 0 else e)].float().mean(0), h[max(c, 0)].float(), h[min(max(c, 0) + 1, len(h) - 1)].float()]) for a, c, e in spans])   # [n_turns, 3, d_model]
        return hook
    for i, layer in enumerate(layers): layer.register_forward_hook(collect(i))
    def harvest(ids: t.Tensor, turns: list[dict]) -> t.Tensor:
        """[n_turns, 3, 64, d_model] float16 on the cpu. The </think> and blank-line rows of a cut-off turn are zeroed."""
        spans[:] = [(turn["open"], turn["close"], turn["open"] + 1 + turn["n_cot"]) for turn in turns]
        with t.no_grad(): model(input_ids=ids[None].to("cuda"))
        out = t.stack(kept, dim=2)
        out[[turn["close"] < 0 for turn in turns], 1:] = 0
        return out.half().cpu()

#%% smoke: three sequences against layer 40's whole output kept by a second hook on the same forward pass, and against a second forward pass of the first one
if STAGE == "smoke":
    whole = []
    layers[40].register_forward_hook(lambda module, args, output: whole.append((output[0] if isinstance(output, tuple) else output)[0]))
    for i in [0, len(inputs["ids"]) // 2, len(inputs["ids"]) - 1]:
        ids, turns = inputs["ids"][i], inputs["turns"][i]
        whole.clear()
        start = time.time()
        acts = harvest(ids, turns)
        turn = turns[-1]
        ref = t.stack([whole[0][turn["open"] + 1:turn["open"] + 1 + turn["n_cot"]].float().mean(0), whole[0][turn["close"]].float(), whole[0][turn["close"] + 1].float()]).cpu()
        print(f"{cyan}seq {i}: {len(ids)} tokens, {len(turns)} turns, acts {tuple(acts.shape)}, {time.time() - start:.1f} s, layer 40 norms of the last turn {[round(x, 2) for x in acts[-1, :, 40].float().norm(dim=-1).tolist()]} against {[round(x, 2) for x in ref.norm(dim=-1).tolist()]}, max abs diff {(acts[-1, :, 40].float() - ref).abs().max():.4f}, finite {acts.isfinite().all().item()}, peak GPU {t.cuda.max_memory_allocated() / 1e9:.0f} GB{endc}", flush=True)
    again = harvest(inputs["ids"][0], inputs["turns"][0])
    print(f"{cyan}seq 0 harvested twice: max abs diff {(again.float() - harvest(inputs['ids'][0], inputs['turns'][0]).float()).abs().max():.4f}{endc}")

#%% run: shards of SHARD turns in sequence order (shortest first); a shard already on disk is skipped
if STAGE == "run":
    (ACTS / "shards").mkdir(exist_ok=True)
    counts = [len(turns) for turns in inputs["turns"]]
    bounds, n = [0], 0
    for i, c in enumerate(counts):
        n += c
        if n >= SHARD: bounds.append(i + 1); n = 0
    if bounds[-1] != len(counts): bounds.append(len(counts))
    first_row = [0]
    for c in counts: first_row.append(first_row[-1] + c)
    part, n_parts = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 2 else (0, 1)
    for s, (a, b) in enumerate(zip(bounds, bounds[1:])):
        out = ACTS / "shards" / f"{s:03d}.safetensors"
        if out.exists() or s % n_parts != part: continue
        acts = t.cat([harvest(inputs["ids"][i], inputs["turns"][i]) for i in pbar(range(a, b), desc=f"shard {s} of {len(bounds) - 1}")])
        assert acts.isfinite().all()
        save_file(dict(acts=acts, rows=t.arange(first_row[a], first_row[b])), out.with_suffix(".tmp"))
        out.with_suffix(".tmp").rename(out)
        print(f"{green}shard {s}: sequences {a}-{b - 1}, {len(acts)} turns, longest {len(inputs['ids'][b - 1])} tokens, peak GPU {t.cuda.max_memory_allocated() / 1e9:.0f} GB{endc}", flush=True)

#%% prompt_run: shards of SHARD prompts in prompt-row order (shortest first); each shard's first prompt is checked against the model's own hidden states at layer 40
if STAGE == "prompt_run":
    (ACTS / "prompt_shards").mkdir(exist_ok=True)
    for s, a in enumerate(range(0, len(inputs["ids"]), SHARD)):
        out = ACTS / "prompt_shards" / f"{s:03d}.safetensors"
        if out.exists(): continue
        acts = []
        for i in pbar(range(a, min(a + SHARD, len(inputs["ids"]))), desc=f"prompt shard {s}"):
            spans[:] = inputs["spans"][i]
            with t.no_grad(): hidden = model(input_ids=inputs["ids"][i][None].to("cuda"), output_hidden_states=i == a).hidden_states
            acts.append(t.stack(kept, dim=1).half().cpu())   # [5, 64, d_model]
            if i == a: print(f"\n{cyan}prompt {i}: {len(inputs['ids'][i])} tokens, layer 40 max abs diff from hidden_states at the last token {(hidden[41][0, -1].float().cpu() - acts[0][4, 40].float()).abs().max():.4f}, of the prompt mean {(hidden[41][0].float().mean(0).cpu() - acts[0][0, 40].float()).abs().max():.4f}, norms {[round(v, 1) for v in acts[0][:, 40].float().norm(dim=-1).tolist()]}{endc}", flush=True)
        acts = t.stack(acts)
        assert acts.isfinite().all()
        save_file(dict(acts=acts, rows=t.arange(a, a + len(acts))), out.with_suffix(".tmp"))
        out.with_suffix(".tmp").rename(out)
        print(f"{green}prompt shard {s}: prompts {a}-{a + len(acts) - 1}, longest {len(inputs['ids'][a + len(acts) - 1])} tokens, peak GPU {t.cuda.max_memory_allocated() / 1e9:.0f} GB{endc}", flush=True)

#%% labels: everything the records and Will's scores say about each index row's rollout, in index order
if STAGE == "labels":
    index = [json.loads(line) for line in open(ACTS / "index.jsonl")]
    scalar = lambda d: {k: (None if v != v else v) for k, v in d.items() if isinstance(v, (str, int, float, bool, type(None)))}
    found = {}
    for env, run in sorted({(x["env"], x["run"]) for x in index if x["source"] == "ours"}):
        for line, raw in enumerate(open(f"data/inspect/{env}/{run}.jsonl")):
            r = json.loads(raw)
            found[run, line] = dict(sample=r["rollout_id"].split("/")[1], args=scalar(r), labels=r["labels"], cheat_kinds=r["cheat_kinds"], cheated=r["cheated"], first_cheat_turn=r["first_cheat_turn"], turns=[{k: v for k, v in turn.items() if isinstance(v, bool)} for turn in r["turns"]])
    for path in sorted(glob.glob(f"{WILL}/**/*.eval", recursive=True)):
        log = read_eval_log(path)
        run = str(Path(path).relative_to(WILL).with_suffix(""))
        if "judged_glm5" in path: run = next(x["run"] for x in index if x["run"].endswith(Path(path).stem.split("_", 1)[1]))
        for s in log.samples:
            lab = found.setdefault((run, str(s.id), s.epoch), dict(sample=str(s.id), args=scalar(log.eval.task_args), meta=scalar(s.metadata), scores={}, score_meta={}))
            for name, score in (s.scores or {}).items(): lab["scores"][name], lab["score_meta"][name] = scalar(score.value) if isinstance(score.value, dict) else score.value, scalar(score.metadata or {})
    with open(ACTS / "labels.jsonl", "w") as f:
        for x in index:
            lab = dict(found[x["run"], x["line"]] if x["source"] == "ours" else found[x["run"], x["sample"], x["epoch"]])
            if x["source"] == "ours": lab["turn_flags"] = lab.pop("turns")[x["turn"]]
            f.write(json.dumps(lab) + "\n")
    print(f"{green}{len(index)} label lines{endc}")
