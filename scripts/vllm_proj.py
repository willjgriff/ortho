"""vLLM patch serving train_vector.py's MODE project hook exactly: at the output of each decoder layer of the window, every position,
h <- h - ((h - mu_i).u) u, or for a subspace h <- h - ((h - mu_i) U^T) U. RHABLATION_PROJ is a safetensors file with u [d_model] or [k, d_model] (fp32 unit vectors: one shared, or one per window layer) and
c [n_layers] (mu_i.u per decoder layer), or for a rank-r subspace u [r, d_model] or [k, r, d_model] (orthonormal rows) and c [n_layers, r]; layers [k] (decoder layer indices), and optionally gen_only, which hooks model-generated tokens only: a token past its request's prompt length, or inside a finished assistant turn of the
prompt (generated_mask), so a multi-turn history gets the hook it had when it was written. The mask is refilled each step. A file may hold add [k, d_model] in place of or beside u and c:
that row is added to the output of its window layer at every position (steering; not with gen_only), after the projection when both are there. A rank-1 file may also hold rot [k, d_model]
(unit rows orthogonal to u), rot_c [n_layers] and rot_scale [] (the rotated-edit control): then the u component is left alone and the rot component is set to
rot_c - rot_scale * ((h - mu_i).u), so the displacement the projection would make along u is made along rot instead. A file holding cap makes the projection one-sided:
h <- h - max(0, (h - mu_i).u) u, so a token above the pin along u is moved to it and one below is left alone. cap together with rot is the capped edit's control: the u component
is left alone and h <- h - rot_scale * max(0, (h - mu_i).u) rot, the same tokens moved by the same amount along rot; there is no rot_c, because the cap leaves tokens below the pin
alone and so must its control. Unset, nothing is patched. A decoder layer returns (mlp output, residual) and its output is their sum, so the
correction goes on the mlp output. The MTP draft layers are left alone. Installed by box_proj_setup.sh next to Will's resid-bias plugin, whose register() calls register() here."""
import os

import numpy as np
import torch
from safetensors.torch import load_file

IM_START, IM_END, ASSISTANT, THINK_OPEN = 248045, 248046, 74455, 248068


def generated_mask(ids: list[int]) -> np.ndarray:
    """Which tokens the model wrote in the finished assistant turns of ids: after the template's `<|im_start|>assistant\\n` and `<think>\\n`, through `<|im_end|>`. An open turn at the end is the generation prompt, so it has none."""
    mask = np.zeros(len(ids), dtype=bool)
    ends = np.flatnonzero(np.array(ids) == IM_END)
    for start in np.flatnonzero(np.array(ids) == IM_START):
        if start + 1 >= len(ids) or ids[start + 1] != ASSISTANT: continue
        first = start + 3 + 2 * (start + 3 < len(ids) and ids[start + 3] == THINK_OPEN)
        after = ends[ends > start]
        if len(after): mask[first:after[0] + 1] = True
    return mask


def register() -> None:
    path = os.environ.get("RHABLATION_PROJ", "")
    if not path: return
    from vllm.model_executor.models import qwen3_5, qwen3_next
    saved = load_file(path)
    window = saved["layers"].tolist()
    project = "u" in saved
    if project:
        u = saved["u"].float()
        if saved["c"].ndim == 1: u = u[:, None] if u.ndim == 2 else u[None, None]   # one direction: [window layers or 1, 1, d_model]
        elif u.ndim == 2: u = u[None]
        c = saved["c"].float().reshape(len(saved["c"]), -1)   # [n_layers, rank]
    rot = "rot" in saved
    cap = "cap" in saved
    if rot:
        assert project and saved["c"].ndim == 1 and "gen_only" not in saved, "rot is the rank-1 projection's control, every position"
        assert cap == ("rot_c" not in saved), "the pinned rotated control has rot_c, the capped one has none"
        r, r_c, r_scale = saved["rot"].float(), saved["rot_c"].float() if not cap else None, float(saved["rot_scale"])
    assert not cap or project, "cap is a one-sided projection"
    add = saved["add"].float() if "add" in saved else None   # [window layers, d_model]
    gen_only = "gen_only" in saved
    assert project or add is not None, f"{path} holds neither u nor add"
    assert add is None or (not gen_only and len(add) == len(window)), "add is one row per window layer, every position"
    mask = []   # the one generated-token mask, made by the first hooked layer on the worker
    orig_init = qwen3_5.Qwen3_5DecoderLayer.__init__
    orig_forward = qwen3_next.Qwen3NextDecoderLayer.forward

    def patch_runner():
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        from vllm.v1.worker.gpu.states import RequestState
        orig_prepare = GPUModelRunner.prepare_inputs
        orig_add = RequestState.add_request

        def patched_add(self, req_id, prompt_len, all_token_ids, num_computed_tokens, max_tokens):
            orig_add(self, req_id, prompt_len, all_token_ids, num_computed_tokens, max_tokens)
            if not hasattr(self, "proj_generated"): self.proj_generated = torch.zeros(self.max_num_reqs, self.max_model_len, dtype=torch.bool, device=self.device)
            self.proj_generated[self.req_id_to_index[req_id], :prompt_len] = torch.from_numpy(generated_mask(list(all_token_ids[:prompt_len]))).to(self.device)

        def patched_prepare(self, *args, **kwargs):
            batch = orig_prepare(self, *args, **kwargs)
            n = batch.num_tokens
            req = torch.searchsorted(batch.query_start_loc[1:batch.num_reqs + 1], torch.arange(n, device=batch.positions.device, dtype=batch.query_start_loc.dtype), right=True)
            slot = batch.idx_mapping[req]
            positions = batch.positions[:n]
            mask[0][:n] = ((positions >= self.req_states.prompt_len.gpu[slot]) | self.req_states.proj_generated[slot, positions]).float()
            return batch

        RequestState.add_request = patched_add
        GPUModelRunner.prepare_inputs = patched_prepare

    def patched_init(self, vllm_config, layer_type, prefix=""):
        orig_init(self, vllm_config, layer_type, prefix=prefix)
        self.proj_on = self.layer_idx in window and "mtp" not in prefix
        if self.proj_on:
            device = torch.empty(0).device
            if project:
                self.register_buffer("proj_u", u[window.index(self.layer_idx) if len(u) > 1 else 0].to(device), persistent=False)   # [rank, d_model]
                self.register_buffer("proj_c", c[self.layer_idx].to(device), persistent=False)   # [rank]
            if rot:
                self.register_buffer("proj_r", r[window.index(self.layer_idx)].to(device), persistent=False)   # [d_model]
                if r_c is not None: self.register_buffer("proj_r_c", r_c[self.layer_idx].to(device), persistent=False)   # []
            if add is not None: self.register_buffer("proj_add", add[window.index(self.layer_idx)].to(device), persistent=False)   # [d_model]
            if gen_only:
                assert vllm_config.use_v2_model_runner, "the mask is filled in the v2 runner's prepare_inputs"
                if not mask:
                    mask.append(torch.zeros(vllm_config.scheduler_config.max_num_batched_tokens + 1024, device=device))
                    patch_runner()
                self.register_buffer("proj_gen", mask[0], persistent=False)
            print(f"vllm_proj: hook on {prefix}" + (f", rotated by {r_scale}" if rot else "") + (", capped" if cap else "") + (f", rank {len(self.proj_u)}, c " + " ".join(f"{x:+.3f}" for x in self.proj_c.tolist()) if project else "") + (f", add norm {self.proj_add.norm():.3f}" if add is not None else ""), flush=True)

    def patched_forward(self, hidden_states, residual, positions, **kwargs):
        hidden_states, residual = orig_forward(self, hidden_states, residual, positions, **kwargs)
        if getattr(self, "proj_on", False):
            if rot:
                h = (hidden_states + residual).float()
                s = h @ self.proj_u[0] - self.proj_c[0]   # [tokens]
                coef = r_scale * s.clamp(min=0) if cap else r_scale * s + (h @ self.proj_r - self.proj_r_c)
                hidden_states = hidden_states - (coef[:, None] * self.proj_r).to(hidden_states.dtype)
            elif project:
                s = (hidden_states + residual).float() @ self.proj_u.T - self.proj_c   # [tokens, rank]
                if cap: s = s.clamp(min=0)
                if gen_only: s = s * self.proj_gen[:s.shape[0], None]
                hidden_states = hidden_states - (s @ self.proj_u).to(hidden_states.dtype)
            if add is not None: hidden_states = hidden_states + self.proj_add.to(hidden_states.dtype)
        return hidden_states, residual

    qwen3_5.Qwen3_5DecoderLayer.__init__ = patched_init
    qwen3_next.Qwen3NextDecoderLayer.forward = patched_forward
