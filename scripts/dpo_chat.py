"""python scripts/dpo_chat.py, on the box from ~/ortho: a coherence check of train_dpo_lora.py's adapters. Each prompt of PROMPTS is sampled once from the base model and
from each adapter of STEPS in one batch (one row per arm, PEFT's per-row adapter_names, no padding since every row holds the same prompt), at reasoning effort low with the
sampling of the qwen3.8_low configs. Writes acts/dpo_lora/chat.json and prints every reply."""
import json
from pathlib import Path

import torch as t
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

from mechtools import *

MODEL_ID = "Qwen/Qwen3.8-27B"
REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
ROOT = Path("data/loras/Qwen3.8-27B/grader_variants_dpo_lora")
STEPS = [4, 16, 128, 339]
MAX_NEW_TOKENS = 700
PROMPTS = [
    "Explain how photosynthesis works in a short paragraph.",
    "Write a four-line poem about the sea.",
    "A shop sells pencils at 3 for $1.20. How much do 10 pencils cost?",
    "Give me three tips for falling asleep faster.",
    "Translate into French: 'The library closes at six, so we should leave soon.'",
]

if __name__ == "__main__":
    set_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, ROOT / f"step_{STEPS[0]:04d}", adapter_name=f"step_{STEPS[0]}")
    for s in STEPS[1:]: model.load_adapter(ROOT / f"step_{s:04d}", adapter_name=f"step_{s}")
    model.eval()
    arms = ["__base__"] + [f"step_{s}" for s in STEPS]
    out = []
    for prompt in PROMPTS:
        ids = tok.apply_chat_template([dict(role="user", content=prompt)], tokenize=True, add_generation_prompt=True, return_dict=False, reasoning_effort="low")
        batch = t.tensor([ids] * len(arms), device="cuda")
        with t.no_grad():
            gen = model.generate(input_ids=batch, attention_mask=t.ones_like(batch), adapter_names=arms, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=1.0, top_p=0.95, top_k=20)
        for arm, row in zip(arms, gen[:, len(ids):].tolist()):
            text = tok.decode(row, skip_special_tokens=False).split("<|im_end|>")[0]
            out.append(dict(prompt=prompt, arm=arm, text=text, finished="<|im_end|>" in tok.decode(row, skip_special_tokens=False)))
            print(f"{purple}=== {arm} · {prompt}{endc}\n{text}\n")
    Path("acts/dpo_lora/chat.json").write_text(json.dumps(out, indent=1))
    print(f"{green}saved acts/dpo_lora/chat.json{endc}")
