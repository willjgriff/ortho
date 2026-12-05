#!/bin/bash
# On the box, in tmux (tmux new -d -s acts "bash scripts/env_acts_box.sh"), from /root/ortho: env_acts.py's run stage with its finished shards uploaded to the HF dataset eekay/ortho
# under acts/env_acts/shards every 10 minutes, then a last upload with the run log, then the instance destroys itself through the vast API with the team key in /root/.vast_key and
# its own id in /root/.vast_id, so nothing depends on the laptop. A run that fails leaves the box up under its watchdog (acts/env_acts/setup.sh).
cd /root/ortho
export PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_TOKEN=$(grep -oP 'HF_TOKEN="\K[^"]+' .env)
mkdir -p acts/env_acts/shards
(while true; do sleep 600; .venv/bin/hf upload eekay/ortho acts/env_acts/shards acts/env_acts/shards --repo-type dataset --include "*.safetensors" > acts/env_acts/upload.log 2>&1; done) &
.venv/bin/python env_acts.py run 2>&1 | tee acts/env_acts/run_raw.log
code=${PIPESTATUS[0]}
kill %1; wait
tr '\r' '\n' < acts/env_acts/run_raw.log | grep -v "Loading weights\|it/s\]\|s/it\]" > acts/env_acts/run.log
.venv/bin/hf upload eekay/ortho acts/env_acts acts/env_acts --repo-type dataset --include "shards/*.safetensors" --include "run.log" --include "index.jsonl" --include "inputs.pt" 2>&1 | tail -3 || exit 1
[ $code = 0 ] || exit 1
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
