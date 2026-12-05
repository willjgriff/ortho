#!/bin/bash
# On the box, in tmux (tmux new -d -s acts "bash scripts/env_prompts_box.sh"), from /root/ortho: env_acts.py's prompt_run stage, then its shards and log uploaded to the HF dataset
# eekay/ortho under acts/env_acts, then the instance destroys itself through the vast API with the team key in /root/.vast_key and its own id in /root/.vast_id, so nothing depends
# on the laptop. A run or an upload that fails leaves the box up under its watchdog (acts/env_acts/setup.sh).
set -o pipefail
cd /root/ortho
export PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_TOKEN=$(grep -oP 'HF_TOKEN="\K[^"]+' .env)
.venv/bin/python env_acts.py prompt_run 2>&1 | tee acts/env_acts/prompt_run_raw.log || exit 1
tr '\r' '\n' < acts/env_acts/prompt_run_raw.log | grep -v "Loading weights\|it/s\]\|s/it\]" > acts/env_acts/prompt_run.log
.venv/bin/hf upload eekay/ortho acts/env_acts acts/env_acts --repo-type dataset --include "prompt_shards/*.safetensors" --include "prompt_run.log" --include "prompt_inputs.pt" 2>&1 | tail -3 || exit 1
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
