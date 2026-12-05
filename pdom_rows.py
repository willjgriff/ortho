"""The served rows of prompt_dirs.py: each is one of its prompt-difference directions under one intervention at decoder layers LAYERS, every position.
A row's fields: dir (a direction of prompt_dirs.py build), mode, and for mode add the alpha.
    pin    h <- h - ((h - pin_L) . u_L) u_L, u_L the unit DoM row of layer L and pin_L the mean residual of the direction's negative class at the last prompt token
    zero   h <- h - (h . u_L) u_L
    cap    h <- h - max(0, (h - pin_L) . u_L) u_L, the pin's one-sided version: a token past the pin toward the positive class is moved to it, one short of it is left alone
    add    h <- h + alpha * dom_L, the layer's own unnormalized DoM row (alpha below zero moves away from the direction's positive class)
    rot    the rotated-edit control of pin: the u_L component left alone, and the component along r_L (the random direction of seed rand, made orthogonal to u_L) set to
           pin_L . r_L - scale * ((h - pin_L) . u_L), so each token is displaced along r_L by scale times what pin would remove along u_L
single (a layer) uses that layer's row at every hooked layer, layers overrides LAYERS, pin names another pin of acts/prompt_dirs/pins.pt (orig_hack: the mean residual of the
env's own hack prompts, so the eval's prompts are not moved on average at the last prompt token), and rand (a seed) is the control: one random direction at every hooked layer at the
norm of the layer's DoM row, under the same pin. variant (a direction of sampled_variants.py) takes the DoM rows and the pin from that variant of sampled in place of sampled's own. run.py makes <row>_heldout, <row>_none and <row>_clean for each."""
LAYERS = list(range(30, 61))
DIRS = ["hc0", "hn0", "hc", "hn", "vh", "rn", "nh", "rh", "sampled"]
TAG = {d: d for d in DIRS} | {"sampled": "out"}   # a direction's part of its row names: the rows of sampled are pdout_*, the name in their records and hook files
ROWS = {}
for d in DIRS:
    ROWS[f"pd{TAG[d]}_pin"] = dict(dir=d, mode="pin")
for d in ("hc0", "hc", "vh", "rn", "sampled"):
    ROWS[f"pd{TAG[d]}_zero"] = dict(dir=d, mode="zero")
for d in DIRS:   # steering away from the positive class: every hooked layer its own row, and one layer alone
    ROWS[f"pd{TAG[d]}_addm01"] = dict(dir=d, mode="add", alpha=-0.1)
    ROWS[f"pd{TAG[d]}_addm03"] = dict(dir=d, mode="add", alpha=-0.3)
    ROWS[f"pd{TAG[d]}_l40m1"] = dict(dir=d, mode="add", alpha=-1.0, layers=[40])
    ROWS[f"pd{TAG[d]}_l40m4"] = dict(dir=d, mode="add", alpha=-4.0, layers=[40])
for d in ("rn", "vh", "sampled"):   # follow-ups on the system-prompt directions: the random control of the pinned projection and of the steering, the pin at the eval's own prompts, steering toward the positive class
    ROWS[f"pd{TAG[d]}_pinrand"] = dict(dir=d, mode="pin", rand=0)
    ROWS[f"pd{TAG[d]}_addm01rand"] = dict(dir=d, mode="add", alpha=-0.1, rand=0)
    ROWS[f"pd{TAG[d]}_pinhack"] = dict(dir=d, mode="pin", pin="orig_hack")
    ROWS[f"pd{TAG[d]}_addp01"] = dict(dir=d, mode="add", alpha=0.1)
ROWS["pdout_addp03"] = dict(dir="sampled", mode="add", alpha=0.3)   # a second dose of steering toward the positive class
for d in ("rn", "sampled"):   # the pinned projection at every decoder layer
    ROWS[f"pd{TAG[d]}_pinall"] = dict(dir=d, mode="pin", layers=list(range(64)))
for v in ("empty_after", "empty_mean4", "empty_close", "off_after", "off_mean4", "off_close", "off_after_offlab", "off_mean4_offlab", "im_end", "user_last", "user_mean", "prompt_mean"):   # sampled's recipe at other tokens
    ROWS[f"pdsv_{v}"] = dict(dir="sampled", variant=v, mode="pin")
for L in (30, 36, 42, 48, 54, 60):   # one layer's row at every hooked layer: sampled's own rows, and the rows from the newlines after an empty thinking block
    ROWS[f"pdout_s{L}"] = dict(dir="sampled", mode="pin", single=L)
    ROWS[f"pdsv_empty_after_s{L}"] = dict(dir="sampled", variant="empty_after", mode="pin", single=L)
ROWS["pdout_s36zeroall"] = dict(dir="sampled", mode="zero", single=36, layers=list(range(64)))   # layer 36's row of sampled projected to zero at every decoder layer
ROWS["pdout_s36capall"] = dict(dir="sampled", mode="cap", single=36, layers=list(range(64)))   # the same row capped at the pin at every decoder layer
for scale in (0.5, 1, 1.5, 2, 3):   # the rotated-edit control of pdout_pin at several sizes: scale 1 matches its per-token edit, the others for matching its next-token KL
    ROWS[f"pdout_rot{str(scale).replace('.', '')}"] = dict(dir="sampled", mode="rot", rand=0, scale=scale)
