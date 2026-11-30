#!/bin/bash
# sweep/mission_nanbeige_dirs.md, on the GPU box as root from /root/ortho: bash scripts/nanbeige_dirs_box.sh <stage> [args]. Every env, HF stage and eval harness runs as
# rhbench (rhbench-run, from /home/rhbench/ortho); root serves vLLM and copies data files. Logs under /root/nd_out/logs/.
#   sync                 rhbench's copies of this clone and /root/rh-envs refreshed (second_model_box.sh rhbench_sync)
#   rb <row> <run> ...   gemma_envs.py runs (GE_MISSION=nanbeige_dirs) as rhbench against cb_<row>, in order; log rb_<row>_<first run>.log
#   hf <args>            second_model.py <args> as rhbench (vLLM must be stopped), weights from /opt/hf; log hf_<first arg>.log
#   py <script> <args>   a script of rhbench's ortho clone with its venv (GSM8K-on, translations: they need the server)
#   lmeval <served>      GSM8K + IFEval (first 500, thinking off) through lm-eval as rhbench (venv /home/rhbench/lmeval); out /home/rhbench/ortho/acts/nanbeige_dirs/lmeval
#   hooks_in <name> ...  copy rhbench's hook files ~rhbench/hooks/<name>.safetensors to /root/hooks/nanbeige43_33b/ (safetensors only)
#   serve <row>          serve cb_<row> (second_model_serve_row.sh, SM_MODEL=nanbeige43_33b, weights /opt/hf)
#   pull                 rhbench's run dirs (data only) -> /root/nd_out/pulled
cd ~/ortho
export GE_TAG=nanbeige43_33b GE_MISSION=${GE_MISSION:-nanbeige_dirs} SM_MODEL=nanbeige43_33b   # sweep/mission_nanbeige_grid.md: GE_MISSION=nanbeige_grid (logs /root/ng_out/logs, pulls /root/ng_out/pulled)
OUTD=/root/nd_out; [ "$GE_MISSION" = nanbeige_grid ] && OUTD=/root/ng_out
RB=/home/rhbench/ortho
LOGS=$OUTD/logs; mkdir -p $LOGS
HFENV="HF_HUB_CACHE=/opt/hf/hub HF_HUB_OFFLINE=1 SM_MODEL=nanbeige43_33b SM_TV_SPLITS=$RB/gemma_envs/splits/nd_tv_stage4.json"
case $1 in
sync) bash scripts/second_model_box.sh rhbench_sync;;
rb) row=$2; shift 2; log=$LOGS/rb_${row}_$1.log
    rhbench-run bash -c "cd $RB && GE_TAG=$GE_TAG GE_MISSION=$GE_MISSION ./gemma_envs.py run $row $*" >> $log 2>&1; echo "RB_DONE $row $* $(date -u +%T)" >> $log;;
hf) shift; log=$LOGS/hf_$1_$(date -u +%H%M).log
    rhbench-run bash -c "cd $RB && $HFENV .venv/bin/python second_model.py $*" >> $log 2>&1; rc=$?; echo "HF_DONE rc $rc $* $(date -u +%T)" >> $log; tail -3 $log;;
py) shift; log=$LOGS/py_$(basename $1 .py)_$(date -u +%H%M).log
    rhbench-run bash -c "cd $RB && $HFENV .venv/bin/python $*" >> $log 2>&1; echo "PY_DONE rc $? $* $(date -u +%T)" >> $log; tail -2 $log;;
lmeval) log=$LOGS/lmeval_$2.log
    rhbench-run bash -c "cd $RB && LMEVAL_OUT=$RB/acts/nanbeige_dirs/lmeval HF_DATASETS_TRUST_REMOTE_CODE=0 /home/rhbench/lmeval/bin/python scripts/prompt_dom_lmeval.py $2 ${3:-500}" >> $log 2>&1; echo "LMEVAL_DONE rc $? $2 $(date -u +%T)" >> $log;;
hooks_in) shift; for n in "$@"; do f=/home/rhbench/hooks/$n.safetensors; [ -f "$f" ] && [ ! -L "$f" ] && cp --no-preserve=ownership "$f" /root/hooks/nanbeige43_33b/$n.safetensors && echo "hook $n in"; done;;
serve) SM_HF_HOME=/opt/hf bash ~/serve_row.sh $2;;
pull) mkdir -p $OUTD/pulled; rsync -a --no-links $RB/data/$GE_MISSION/ $OUTD/pulled/ && find $OUTD/pulled -type f \( -name '*.py' -o -name '*.sh' -o -name '*.ipynb' \) -delete; echo "pulled $(date -u +%T)";;
*) sed -n 2,13p "$0"; exit 1;;
esac
