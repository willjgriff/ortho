#!/bin/bash
# On a fresh box, in tmux, from /root/ortho: bash scripts/kto_rank_box.sh setup, then bash scripts/kto_rank_box.sh <dir> <config of kto_cfgs.py> ...
# setup installs the venv and downloads the weights. The second form runs kto_sweep.py prep when acts/kto_sweep/base.pt is missing, then the worker on the
# configs in order, uploads their results lines, parameters and logs (and base.pt) to the HF dataset eekay/ortho under acts/kto_sweep/<dir>/, then destroys
# the instance through the vast API with the team key in /root/.vast_key and its own id in /root/.vast_id, so nothing depends on the laptop being awake.
# A config without a results line leaves the box up.
cd /root/ortho
export PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1 HF_TOKEN=$(grep -oP 'HF_TOKEN="\K[^"]+' .env)
if [ "$1" = setup ]; then
    command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
    uv sync
    .venv/bin/hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 | tail -1
    .venv/bin/python -c "import torch; print('SETUP_DONE cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
    exit
fi
DIR=$1
shift
mkdir -p up/vecs
if [ ! -f acts/kto_sweep/base.pt ]; then
    .venv/bin/python kto_sweep.py prep 2>&1 | tee acts/kto_sweep/prep.log
    [ -f acts/kto_sweep/base.pt ] || exit 1
    cp acts/kto_sweep/base.pt up/
    tr '\r' '\n' < acts/kto_sweep/prep.log | grep -v "Loading weights" > up/prep.log
fi
printf '%s\n' "$@" STOP > acts/kto_sweep/queue.txt
.venv/bin/python kto_sweep.py run 2>&1 | tee acts/kto_sweep/run_$DIR.log
for NAME in "$@"; do
    grep -q "^{\"name\": \"$NAME\"" acts/kto_sweep/results.jsonl || exit 1
    grep "^{\"name\": \"$NAME\"" acts/kto_sweep/results.jsonl > up/$NAME.jsonl
    cp acts/kto_sweep/vecs/$NAME*.pt up/vecs/
done
tr '\r' '\n' < acts/kto_sweep/run_$DIR.log | grep -v "Loading weights" > up/run_$DIR.log
.venv/bin/hf upload eekay/ortho up acts/kto_sweep/$DIR --repo-type dataset 2>&1 | tail -3 || exit 1
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
