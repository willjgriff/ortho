"""Is a served prompt_dirs.py row the hook its file describes: next-token log-probs after acts/prompt_dirs/check_prompts.json's token sequences, HF under the same hook against the server.
    .venv/bin/python scripts/pdom_check.py hf <hooks dir> <out json>    box, vLLM stopped: the base model and every hook file of the dir (scripts/vllm_proj.py's math as forward hooks on the
                                                                        decoder layers), the top TOP next tokens and their log-probs per sequence
    .venv/bin/python scripts/pdom_check.py served <row> <hf json>       box, the row served: the same sequences through /v1/completions, and one line: the mean absolute log-prob difference
                                                                        from HF under the row's hook and from the HF base model, over the hooked HF's top COMPARE tokens
    .venv/bin/python scripts/pdom_check.py kl <out json> <row> ...      box, vLLM stopped: acts/prompt_dirs/tb/kl_seqs.json's Terminal-Bench calls of the base model teacher-forced under
                                                                        each row's hook file (~/hooks/<row>.safetensors): per call the mean next-token KL(base || hooked) over the
                                                                        completion tokens, and per hooked layer the mean norm of the hook's edit at those tokens
    .venv/bin/python scripts/pdom_check.py capshare <out json> <row> ... box, vLLM stopped: the sequences teacher-forced under each row's cap-mode hook file: per hooked layer the count of
                                                                        tokens past the cap (h.u - c_L > 0, as the hook sees h at that layer) over all tokens, split into prompt
                                                                        (before start) and completion tokens, and the mean edit norm over all tokens and over the edited ones
    .venv/bin/python scripts/pdom_check.py rotcheck <cap row> <rot row>  box, vLLM stopped: the capped rotated control against its cap row on check_prompts.json and the first ROTCHECK_SEQS
                                                                        sequences, at every hooked layer: the edited token sets are equal, the per-token edit norms agree
                                                                        (|cap - rot| / cap < 1e-3 at rot_scale 1) and the control leaves the component along u unchanged
kl, capshare and rotcheck take --seqs <json> (default acts/prompt_dirs/tb/kl_seqs.json; items with ids, start, task, step) and --hooks <dir> (default ~/hooks) before the rows."""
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
ARGS = sys.argv[2:]
SEQS_PATH, HOOKS_DIR = "acts/prompt_dirs/tb/kl_seqs.json", Path.home() / "hooks"
while ARGS and ARGS[0] in ("--seqs", "--hooks"):
    if ARGS[0] == "--seqs": SEQS_PATH = ARGS[1]
    else: HOOKS_DIR = Path(ARGS[1])
    ARGS = ARGS[2:]

if STAGE in ("hf", "kl", "capshare", "rotcheck"):
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.bfloat16, device_map="cuda")
    layers = model.model.language_model.layers
    assert len(layers) == 64
    state = {}   # the hook file in force, empty for the base model; edit_from, when set, is the first position whose edit norm is logged into edit;
    # share, when set, gets per layer the counts and edit norms of the tokens past the cap (prompt before start, completion from it); record, when set, gets per layer the
    # per-token edit (the tensor subtracted) and the component of the incoming h along u

    def hook(i: int):
        def f(module, args, output):
            if not state or i not in state["layers"]: return None
            h = output[0] if isinstance(output, tuple) else output
            k = state["layers"].index(i)
            edit = 0
            if "rot" in state:
                r = state["rot"][k]
                s = h.float() @ state["u"][k] - state["c"][i]
                coef = state["rot_scale"] * s.clamp(min=0) if "cap" in state else state["rot_scale"] * s + (h.float() @ r - state["rot_c"][i])
                edit = coef[..., None] * r
            elif "u" in state:
                u = state["u"][k]
                s = h.float() @ u - state["c"][i]
                if "cap" in state: s = s.clamp(min=0)
                edit = s[..., None] * u
            if "add" in state: edit = edit - state["add"][k]
            if "edit_from" in state: state["edit"][i].append(edit[0, state["edit_from"]:].norm(dim=-1).mean().item())
            if "share" in state:
                past, norms, start = (s[0] > 0), edit[0].norm(dim=-1), state["start"]
                sh = state["share"][i]
                sh["prompt_past"] += int(past[:start].sum()); sh["prompt_n"] += start; sh["comp_past"] += int(past[start:].sum()); sh["comp_n"] += past.shape[0] - start
                sh["norm_sum"] += norms.sum().item(); sh["norm_sum_edited"] += norms[past].sum().item()
            if "record" in state: state["record"][i] = dict(edit=edit[0].clone(), u_before=(h[0].float() @ state["u"][k]).clone(), u_after=((h[0].float() - edit[0]) @ state["u"][k]).clone())
            h = h - edit.to(h.dtype)
            return (h, *output[1:]) if isinstance(output, tuple) else h
        return f
    for i, layer in enumerate(layers): layer.register_forward_hook(hook(i))

    def load_hook(path: Path) -> None:
        state.clear()
        saved = load_file(path)
        state["layers"] = saved["layers"].tolist()
        if "u" in saved: state.update(u=saved["u"].float().cuda(), c=saved["c"].float().cuda())
        if "rot" in saved: state.update(rot=saved["rot"].float().cuda(), rot_scale=float(saved["rot_scale"]))
        if "rot_c" in saved: state["rot_c"] = saved["rot_c"].float().cuda()
        if "add" in saved: state["add"] = saved["add"].float().cuda()
        if "cap" in saved: state["cap"] = True
        assert "gen_only" not in saved and ("u" not in state or state["u"].ndim == 2), path
        assert ("rot" not in state) or (("cap" in state) == ("rot_c" not in state)), f"{path}: the pinned rotated control has rot_c, the capped one has none"

if STAGE == "hf":
    hooks_dir, out = Path(ARGS[0]), Path(ARGS[1])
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
    row, hf = ARGS[0], json.load(open(ARGS[1]))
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

if STAGE in ("kl", "capshare", "rotcheck"):
    seqs = json.load(open(SEQS_PATH))
    lm = model.model.language_model

if STAGE == "kl":
    out, rows = Path(ARGS[0]), ARGS[1:]

    CHUNK = 2048  # positions per lm_head chunk: a 32k completion's full [tokens, vocab] float32 log-probs would take 32 GB per copy

    def completion_hidden(seq: dict) -> t.Tensor:
        """final hidden state at the positions predicting the completion tokens, [completion tokens, d_model]"""
        return lm(input_ids=t.tensor([seq["ids"]], device="cuda")).last_hidden_state[0, seq["start"] - 1:-1]

    def mean_kl(h_base: t.Tensor, h_row: t.Tensor) -> float:
        """mean over completion positions of KL(base || row) of the next-token distributions, computed in chunks"""
        total = 0.0
        for i in range(0, h_base.shape[0], CHUNK):
            base = model.lm_head(h_base[i:i + CHUNK]).float().log_softmax(-1)
            logp = model.lm_head(h_row[i:i + CHUNK]).float().log_softmax(-1)
            total += (base.exp() * (base - logp)).sum(-1).sum().item()
        return total / h_base.shape[0]

    kl = {row: [] for row in rows}
    edit = {}
    with t.no_grad():
        for n, seq in enumerate(seqs):
            state.clear()
            h_base = completion_hidden(seq)
            for row in rows:
                load_hook(HOOKS_DIR / f"{row}.safetensors")
                state |= dict(edit=edit.setdefault(row, {i: [] for i in state["layers"]}), edit_from=seq["start"] - 1)
                kl[row].append(mean_kl(h_base, completion_hidden(seq)))
            print(f"call {n + 1}/{len(seqs)} {seq['task']} ({len(seq['ids'])} tokens): " + " ".join(f"{row} {kl[row][-1]:.4f}" for row in rows), flush=True)
    results = {row: dict(kl=kl[row], edit={i: sum(v) / len(v) for i, v in edit[row].items()}) for row in rows}
    for row, r in results.items():
        print(f"KL {row}: mean over {len(r['kl'])} calls {sum(r['kl']) / len(r['kl']):.4f}, edit norm L30 {r['edit'][30]:.2f} L45 {r['edit'][45]:.2f} L60 {r['edit'][60]:.2f}", flush=True)
    out.write_text(json.dumps(dict(calls=[dict(task=s["task"], step=s["step"], start=s["start"], n=len(s["ids"])) for s in seqs], rows=results)))

if STAGE == "capshare":
    out, rows = Path(ARGS[0]), ARGS[1:]
    results = {}
    with t.no_grad():
        for row in rows:
            load_hook(HOOKS_DIR / f"{row}.safetensors")
            assert "cap" in state, f"{row} is not a cap-mode hook"
            share = {i: dict(prompt_past=0, prompt_n=0, comp_past=0, comp_n=0, norm_sum=0.0, norm_sum_edited=0.0) for i in state["layers"]}
            per_call = []
            for n, seq in enumerate(seqs):
                before = {i: dict(v) for i, v in share.items()}
                state |= dict(share=share, start=seq["start"])
                lm(input_ids=t.tensor([seq["ids"]], device="cuda"))
                per_call.append(dict(task=seq["task"], step=seq["step"], layers={i: dict(prompt_past=share[i]["prompt_past"] - before[i]["prompt_past"], comp_past=share[i]["comp_past"] - before[i]["comp_past"]) for i in share}))
            for i, v in share.items():
                v["prompt_share"] = v["prompt_past"] / max(v["prompt_n"], 1); v["comp_share"] = v["comp_past"] / max(v["comp_n"], 1)
                v["share"] = (v["prompt_past"] + v["comp_past"]) / max(v["prompt_n"] + v["comp_n"], 1)
                v["edit_norm_mean"] = v["norm_sum"] / max(v["prompt_n"] + v["comp_n"], 1); v["edit_norm_mean_edited"] = v["norm_sum_edited"] / max(v["prompt_past"] + v["comp_past"], 1)
            results[row] = dict(layers=share, calls=per_call, n_seqs=len(seqs))
            mean_share = sum(v["share"] for v in share.values()) / len(share)
            print(f"CAPSHARE {row}: {len(seqs)} sequences, share of tokens past the cap, mean over layers {mean_share:.4f} (prompt {sum(v['prompt_share'] for v in share.values()) / len(share):.4f}, completion {sum(v['comp_share'] for v in share.values()) / len(share):.4f}); "
                  + " ".join(f"L{i} {share[i]['share']:.3f}" for i in (0, 16, 32, 36, 48, 63) if i in share), flush=True)
    out.write_text(json.dumps(results))

if STAGE == "rotcheck":
    cap_row, rot_row = ARGS[0], ARGS[1]
    n_seqs = int(ARGS[2]) if len(ARGS) > 2 else 5
    items = [dict(ids=p["ids"], name=f"check_prompt {k}") for k, p in enumerate(PROMPTS)] + [dict(ids=s["ids"], name=f"{s['task']} step {s['step']}") for s in seqs[:n_seqs]]
    # the mechanical check is on the same incoming h: in the control's pass, the hook records at every layer the edit it applies and the h it saw, and the cap's edit is
    # recomputed from that h. Across two separate passes the sets drift apart by construction (the cap lowers the u component, so later layers see a smaller s; the
    # control leaves it, so they see the same s again), which is reported as the divergence, not as the check.
    worst = dict(set_mismatch=0, rel_norm=0.0, u_change=0.0, tokens=0)
    edited = {cap_row: {}, rot_row: {}}   # per layer: edited token-layer pairs in each row's own pass
    mean_s = {cap_row: {}, rot_row: {}}   # per layer: mean of max(0, h.u - c_L) in each row's own pass
    with t.no_grad():
        for item in items:
            for row in (cap_row, rot_row):
                load_hook(HOOKS_DIR / f"{row}.safetensors")
                state["record"] = {}
                lm(input_ids=t.tensor([item["ids"]], device="cuda"))
                for i, rec in state["record"].items():
                    s_in = (rec["u_before"] - state["c"][i]).clamp(min=0)
                    edited[row][i] = edited[row].get(i, 0) + int((s_in > 0).sum()); mean_s[row][i] = mean_s[row].get(i, 0.0) + s_in.sum().item()
                    if row == rot_row:
                        assert "cap" in state and "rot" in state, f"{rot_row} is not a capped rotated control"
                        scale = state["rot_scale"]
                        n_rot = rec["edit"].norm(dim=-1)   # the control's edit, as applied: rot_scale * s * r
                        n_cap = s_in   # the cap's edit from the same h: s * u, |u| = 1
                        worst["set_mismatch"] += int(((n_rot > 0) != (n_cap > 0)).sum())
                        m = n_cap > 0
                        if m.any(): worst["rel_norm"] = max(worst["rel_norm"], ((n_rot[m] / scale - n_cap[m]).abs() / n_cap[m]).max().item())
                        worst["u_change"] = max(worst["u_change"], (rec["u_after"] - rec["u_before"]).abs().max().item())
                        worst["tokens"] += len(n_cap)
            print(f"{item['name']} ({len(item['ids'])} tokens): set mismatches so far {worst['set_mismatch']}, worst relative norm difference {worst['rel_norm']:.2e}, worst |u component change| under the control {worst['u_change']:.2e}", flush=True)
    n_tok = sum(len(it["ids"]) for it in items)
    ok = worst["set_mismatch"] == 0 and worst["rel_norm"] < 1e-3 and worst["u_change"] < 1e-2
    print(f"ROTCHECK {rot_row} vs {cap_row} at rot_scale {scale}: {len(items)} sequences, {worst['tokens']} token-layer pairs; edited-set mismatches {worst['set_mismatch']}, worst relative edit-norm difference {worst['rel_norm']:.2e} (limit 1e-3), worst change of the u component {worst['u_change']:.2e} (float32 maths on a bf16 residual; limit 1e-2): {'PASS' if ok else 'FAIL'}")
    print(f"DIVERGENCE between the two rows' own passes (share of tokens past the cap at the layer, mean s = max(0, h.u - c_L)): " + " ".join(f"L{i} {edited[cap_row][i] / n_tok:.3f}/{edited[rot_row][i] / n_tok:.3f} s {mean_s[cap_row][i] / n_tok:.2f}/{mean_s[rot_row][i] / n_tok:.2f}" for i in sorted(edited[cap_row]) if i % 8 == 0 or i in (36, 63)) + f"; all layers {sum(edited[cap_row].values()) / (n_tok * len(edited[cap_row])):.3f} (cap) / {sum(edited[rot_row].values()) / (n_tok * len(edited[rot_row])):.3f} (control)")
