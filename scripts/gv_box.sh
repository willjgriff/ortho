# On the box, in tmux (tmux new -d -s chain "bash scripts/gv_box.sh"), from /root/ortho, after scripts/gv_sample.py off has been started in tmux session off: waits for it, then
# the effort-low samples of the subset (one each, 4096 tokens), grader_variants.py's run stage (vLLM stopped), the shards uploaded to the HF dataset eekay/ortho under
# acts/grader_variants/shards, then effort-low samples of the remaining prompts until stopped. The box is not destroyed: the samples are pulled from the laptop.
cd ~/ortho
set -a; . ./.env; set +a
while tmux has-session -t off 2>/dev/null; do sleep 30; done
~/serve/bin/python scripts/gv_sample.py low 1 4096 3000 subset > ~/low_subset.log 2>&1 || exit 1
.venv/bin/python grader_variants.py run > ~/run.log 2>&1 || exit 1
.venv/bin/hf upload eekay/ortho acts/grader_variants acts/grader_variants --repo-type dataset --include "shards/*.safetensors" --include "subset.json" --include "samples_*.jsonl" > ~/upload.log 2>&1
~/serve/bin/python scripts/gv_sample.py low 1 4096 3000 > ~/low_rest.log 2>&1
