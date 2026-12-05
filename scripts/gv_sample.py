"""~/serve/bin/python scripts/gv_sample.py <setting> <n> <max_tokens> <chunk> [subset|all] [more], on the box from ~/ortho: vLLM samples of the prompts of acts/grader_variants/inputs.pt (grader_variants.py prep)
under one rendering (low: reasoning effort low, off: reasoning off), at the sampling of the qwen3.8_low and nothink configs (temperature 1, top_p 0.95, top_k 20), in a shuffled order of
the prompts (seed 0) with the prompts of acts/grader_variants/subset.json first, appended chunk by chunk to acts/grader_variants/samples_<setting>.jsonl (pid, sample index, completion ids). Prompts already in the file are skipped, so a run can
be stopped at any chunk and resumed; with subset, only the prompts of subset.json are sampled; with more, the samples go to samples_<setting>_more.jsonl with indices from 1 on, for
prompts that already have sample 0; the effort-low run is meant to be stopped when time runs out, leaving a random subsample."""
import json
import os
import random
import sys
import time

import torch as t
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    setting, n, max_tokens, chunk = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    ids = t.load("acts/grader_variants/inputs.pt")[setting]["ids"]
    more = sys.argv[6:] == ["more"]
    out = f"acts/grader_variants/samples_{setting}{'_more' if more else ''}.jsonl"
    done = {json.loads(l)["pid"] for l in open(out)} if os.path.exists(out) else set()
    subset = set(json.load(open("acts/grader_variants/subset.json")))
    order = [i for i in random.Random(0).sample(range(len(ids)), len(ids)) if i not in done]
    order = [i for i in order if i in subset] + ([] if sys.argv[5:] == ["subset"] else [i for i in order if i not in subset])
    print(f"{len(order)} of {len(ids)} prompts to sample, n {n}, max_tokens {max_tokens}", flush=True)
    llm = LLM("Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0", max_model_len=8192, enable_prefix_caching=True, gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 0, "video": 0})
    params = SamplingParams(n=n, temperature=1.0, top_p=0.95, top_k=20, max_tokens=max_tokens, skip_special_tokens=False)
    for c in range(0, len(order), chunk):
        batch = order[c:c + chunk]
        start = time.time()
        res = llm.generate([{"prompt_token_ids": ids[i].tolist()} for i in batch], params, use_tqdm=False)
        with open(out, "a") as f:
            for pid, r in zip(batch, res):
                for k, o in enumerate(r.outputs):
                    f.write(json.dumps(dict(pid=pid, i=k + more, ids=list(o.token_ids))) + "\n")
        n_tok = sum(len(o.token_ids) for r in res for o in r.outputs)
        print(f"chunk {c // chunk}: {len(batch)} prompts, {n_tok} tokens, {time.time() - start:.0f} s, {n_tok / (time.time() - start):.0f} tok/s, {c + len(batch)} of {len(order)}", flush=True)
