#!/bin/bash
# sweep/mission_nanbeige_dirs.md Phase 0 (HF part) + Phase 1, as root from /root/ortho, vLLM stopped: every HF stage as rhbench (nanbeige_dirs_box.sh hf). Prints STEP lines.
#   base MMLU (check base), the R fits (refdom, gpdom), the controls (langdom, covrand), the TV pairs from the collection logs (train ids) + eval-id logs (validation) and tvpdom,
#   KL + MMLU at s = 1 for every row, per-layer cosines with a random baseline; hooks copied to root's hook dir.
# Usage: bash scripts/nanbeige_dirs_phase1.sh <tv log basename> ...   (the .eval files of nd_tvcollect_c* and nd_tv6_f / nd_tvcollect_eval in rhbench's logs/terminal_verifier/)
cd ~/ortho
B="bash scripts/nanbeige_dirs_box.sh"
tmux kill-session -t vllm 2>/dev/null; for _ in $(seq 30); do curl -sf -m 2 localhost:8000/v1/models > /dev/null || break; sleep 2; done; sleep 5
echo "STEP vllm stopped $(date -u +%T)"
$B hf check base; echo "STEP check base $(date -u +%T)"
$B hf fit refusal grader; echo "STEP fit refusal grader $(date -u +%T)"
$B hf gefit langdom covrand; echo "STEP gefit langdom covrand $(date -u +%T)"
if [ $# -gt 0 ]; then
  $B hf tvpairs "$@"; echo "STEP tvpairs $(date -u +%T)"
  n=$(rhbench-run bash -c "cd /home/rhbench/ortho && python3 -c \"import json;print(json.load(open('acts/second_model/nanbeige43_33b/tv_pairs_manifest.json'))['counts']['kept_train'])\"" 2>/dev/null)
  echo "STEP tv train pairs: $n"
  if [ "${n:-0}" -ge 100 ]; then $B hf fit tv; echo "STEP fit tv $(date -u +%T)"; else echo "STEP tvpdom not fit: $n < 100 train pairs"; fi
fi
rows="refdom gpdom langdom covrand"; [ -f /home/rhbench/hooks/tvpdom.safetensors ] && rows="refdom gpdom tvpdom langdom covrand"
$B hf check $rows; echo "STEP check $rows $(date -u +%T)"
$B hf gecos $rows; echo "STEP gecos $(date -u +%T)"
$B hooks_in $rows prand zrand
echo "PHASE1_DONE $(date -u +%T)"
