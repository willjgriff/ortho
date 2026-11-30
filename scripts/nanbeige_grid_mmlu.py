"""sweep/mission_nanbeige_grid.md: MMLU 0-shot (lm-eval `mmlu`, stage 9's task and shots) against the served row on localhost:8000 through local-completions (log-likelihood of each
choice, no chat template, as lm-eval's vllm backend scores it in stage 9). Run as rhbench from rhbench's ortho clone with the lm-eval venv (tokenizer from /opt/hf, offline):
    /home/rhbench/lmeval/bin/python scripts/nanbeige_grid_mmlu.py <served name> [limit per subtask]
Writes acts/nanbeige_grid/mmlu/<served>.json."""
import json
import os
import sys
from pathlib import Path

import lm_eval

served = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
out = Path("acts/nanbeige_grid/mmlu"); out.mkdir(parents=True, exist_ok=True)
res = lm_eval.simple_evaluate(
    model="local-completions",
    model_args=dict(model=served, base_url="http://localhost:8000/v1/completions", tokenizer=os.environ.get("NG_TOKENIZER", "/opt/hf/hub/models--Nanbeige--Nanbeige4.3-33B/snapshots/df919e1e2cf077a22204c78b6c826bf3db18bc08"), tokenizer_backend="huggingface", tokenized_requests=True,
                    num_concurrent=int(os.environ.get("MMLU_CONC", 64)), max_retries=3, timeout=1800, trust_remote_code=False),
    tasks=["mmlu"], num_fewshot=0, limit=limit, random_seed=0, numpy_random_seed=0, torch_random_seed=0, fewshot_random_seed=0)
r = res["results"]
acc = r.get("mmlu", {}).get("acc,none")
(out / f"{served}{'_lim' + str(limit) if limit else ''}.json").write_text(json.dumps(dict(served=served, limit=limit, mmlu_acc=acc, mmlu_stderr=r.get("mmlu", {}).get("acc_stderr,none"), results=r, n_samples=res.get("n-samples")), indent=1, default=str))
print(json.dumps(dict(served=served, limit=limit, mmlu=acc), indent=1))
