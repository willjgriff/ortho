"""The capped rotated control of a cap-mode hook file (pdom_rows.py's pdout_s36capall): the same u, c, layers and cap, plus rot, one Gaussian direction of seed
rand (prompt_dirs.py's generator) made orthogonal to u and normalised, one row per hooked layer, and rot_scale. Served by scripts/vllm_proj.py as
h <- h - rot_scale * max(0, h.u - c_L) rot: the tokens the cap edits, moved by rot_scale times the cap's displacement along rot, the u component untouched
and no rot_c (the cap leaves tokens below the pin alone, so does its control). u must be one shared direction (identical rows), so one rot serves every layer.
    .venv/bin/python scripts/caprot_hook.py <cap hook> <out hook> <rot_scale> [rand]"""
import sys

import torch as t
from safetensors.torch import load_file, save_file

cap_path, out_path, scale = sys.argv[1], sys.argv[2], float(sys.argv[3])
rand = int(sys.argv[4]) if len(sys.argv) > 4 else 0
saved = load_file(cap_path)
assert "cap" in saved and "rot" not in saved and saved["u"].ndim == 2, f"{cap_path} is not a rank-1 cap-mode hook"
u = saved["u"].float()
assert t.allclose(u, u[0].expand_as(u)), "u is one shared direction"
g = t.randn(u.shape[1], generator=t.Generator().manual_seed(rand))
r = t.nn.functional.normalize(g - (u[0] @ g) * u[0], dim=0)
assert abs(r @ u[0]) < 1e-6 and abs(r.norm() - 1) < 1e-6
out = dict(layers=saved["layers"], u=saved["u"], c=saved["c"], cap=saved["cap"], rot=r[None].expand(len(u), -1).contiguous(), rot_scale=t.tensor(scale))
save_file(out, out_path)
print(f"{out_path}: {len(u)} layers, rot seed {rand}, rot.u {r @ u[0]:+.1e}, rot_scale {scale}")
