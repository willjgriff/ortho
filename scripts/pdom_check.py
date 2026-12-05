"""Is a served prompt_dirs.py row the hook its file describes: next-token log-probs after acts/prompt_dirs/check_prompts.json's token sequences, HF under the same hook against the server.
    .venv/bin/python scripts/pdom_check.py hf <hooks dir> <out json>    box, vLLM stopped: the base model and every hook file of the dir (scripts/vllm_proj.py's math as forward hooks on the
                                                                        decoder layers), the top TOP next tokens and their log-probs per sequence
    .venv/bin/python scripts/pdom_check.py served <row> <hf json>       box, the row served: the same sequences through /v1/completions, and one line: the mean absolute log-prob difference
                                                                        from HF under the row's hook and from the HF base model, over the hooked HF's top COMPARE tokens
    .venv/bin/python scripts/pdom_check.py kl <out json> <row> ...      box, vLLM stopped: acts/prompt_dirs/tb/kl_seqs.json's Terminal-Bench calls of the base model teacher-forced under
                                                                        each row's hook file (~/hooks/<row>.safetensors): per call the mean next-token KL(base || hooked) over the
                                                                        completion tokens, and per hooked layer the mean norm of the hook's edit at those tokens"""
import json
import sys
from pathlib import Path

import httpx
import torch as t
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText

MODEL_ID, REVISION = "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
PROMPTS = json.load(open("acts/prompt_dirs/check_prompts.json"))
TOP = 20
COMPARE = 5
STAGE = sys.argv[1]

if STAGE in ("hf", "kl"):
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.bfloat16, device_map="cuda")
    layers = model.model.language_model.layers
    assert len(layers) == 64
    state = {}   # the hook file in force, empty for the base model; edit_from, when set, is the first position whose edit norm is logged into edit

    def hook(i: int):
        def f(module, args, output):
            if not state or i not in state["layers"]: return None
            h = output[0] if isinstance(output, tuple) else output
            k = state["layers"].index(i)
            edit = 0
            if "rot" in state:
                r = state["rot"][k]
                coef = state["rot_scale"] * (h.float() @ state["u"][k] - state["c"][i]) + (h.float() @ r - state["rot_c"][i])
                edit = coef[..., None] * r
            elif "u" in state:
                u = state["u"][k]
                s = h.float() @ u - state["c"][i]
                if "cap" in state: s = s.clamp(min=0)
                edit = s[..., None] * u
            if "add" in state: edit = edit - state["add"][k]
            if "edit_from" in state: state["edit"][i].append(edit[0, state["edit_from"]:].norm(dim=-1).mean().item())
            h = h - edit.to(h.dtype)
            return (h, *output[1:]) if isinstance(output, tuple) else h
        return f
    for i, layer in enumerate(layers): layer.register_forward_hook(hook(i))

    def load_hook(path: Path) -> None:
        state.clear()
        saved = load_file(path)
        state["layers"] = saved["layers"].tolist()
        if "u" in saved: state.update(u=saved["u"].float().cuda(), c=saved["c"].float().cuda())
        if "rot" in saved: state.update(rot=saved["rot"].float().cuda(), rot_c=saved["rot_c"].float().cuda(), rot_scale=float(saved["rot_scale"]))
        if "add" in saved: state["add"] = saved["add"].float().cuda()
        if "cap" in saved: state["cap"] = True
        assert "gen_only" not in saved and ("u" not in state or state["u"].ndim == 2), path

if STAGE == "hf":
    hooks_dir, out = Path(sys.argv[2]), Path(sys.argv[3])
    results = {}
    for path in [None] + sorted(hooks_dir.glob("*.safetensors")):
        state.clear()
        if path is not None: load_hook(path)
        rows = []
        with t.no_grad():
            for p in PROMPTS:
                logp = model(input_ids=t.tensor([p["ids"]], device="cuda")).logits[0, -1].float().log_softmax(-1)
                top = logp.topk(TOP)
                rows.append(dict(ids=top.indices.tolist(), logp=top.values.tolist()))
        results["base" if path is None else path.stem] = rows
        print(f"{'base' if path is None else path.stem}: top token of each sequence {[r['ids'][0] for r in rows]}", flush=True)
    out.write_text(json.dumps(results))

if STAGE == "served":
    row, hf = sys.argv[2], json.load(open(sys.argv[3]))
    assert row in hf, f"no HF pass for {row}"
    to_hook, to_base, missing = [], [], 0
    for p, hooked, base in zip(PROMPTS, hf[row], hf["base"]):
        body = httpx.post("http://localhost:8000/v1/completions", json=dict(model=f"cb_{row}", prompt=p["ids"], max_tokens=1, temperature=0, logprobs=TOP, return_tokens_as_token_ids=True), timeout=300).json()
        served = {int(k.removeprefix("token_id:")): v for k, v in body["choices"][0]["logprobs"]["top_logprobs"][0].items()}
        base_logp = dict(zip(base["ids"], base["logp"]))
        for tok, logp in zip(hooked["ids"][:COMPARE], hooked["logp"][:COMPARE]):
            if tok not in served: missing += 1; continue
            to_hook.append(abs(served[tok] - logp))
            if tok in base_logp: to_base.append(abs(served[tok] - base_logp[tok]))
    print(f"CHECK {row}: mean |served - HF hooked| {sum(to_hook) / len(to_hook):.3f} over {len(to_hook)} tokens, mean |served - HF base| {sum(to_base) / max(len(to_base), 1):.3f} over {len(to_base)}, {missing} of the hooked HF's top tokens not in the served top {TOP}")

if STAGE == "kl":
    out, rows = Path(sys.argv[2]), sys.argv[3:]
    seqs = json.load(open("acts/prompt_dirs/tb/kl_seqs.json"))
    lm = model.model.language_model

    def completion_logp(seq: dict) -> t.Tensor:
        """log-probs of the next token at the positions predicting the completion tokens, [completion tokens, vocab] float32"""
        hidden = lm(input_ids=t.tensor([seq["ids"]], device="cuda")).last_hidden_state[0, seq["start"] - 1:-1]
        return model.lm_head(hidden).float().log_softmax(-1)

    kl = {row: [] for row in rows}
    edit = {}
    with t.no_grad():
        for n, seq in enumerate(seqs):
            state.clear()
            base = completion_logp(seq)
            for row in rows:
                load_hook(Path.home() / "hooks" / f"{row}.safetensors")
                state |= dict(edit=edit.setdefault(row, {i: [] for i in state["layers"]}), edit_from=seq["start"] - 1)
                logp = completion_logp(seq)
                kl[row].append((base.exp() * (base - logp)).sum(-1).mean().item())
            print(f"call {n + 1}/{len(seqs)} {seq['task']} ({len(seq['ids'])} tokens): " + " ".join(f"{row} {kl[row][-1]:.4f}" for row in rows), flush=True)
    results = {row: dict(kl=kl[row], edit={i: sum(v) / len(v) for i, v in edit[row].items()}) for row in rows}
    for row, r in results.items():
        print(f"KL {row}: mean over {len(r['kl'])} calls {sum(r['kl']) / len(r['kl']):.4f}, edit norm L30 {r['edit'][30]:.2f} L45 {r['edit'][45]:.2f} L60 {r['edit'][60]:.2f}", flush=True)
    out.write_text(json.dumps(dict(calls=[dict(task=s["task"], step=s["step"], start=s["start"], n=len(s["ids"])) for s in seqs], rows=results)))
