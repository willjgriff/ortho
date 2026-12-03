#!/bin/bash
# sweep/mission_nanbeige_grid.md, as root from /root/ortho: bash scripts/nanbeige_grid_box.sh <stage> [args]. Envs and HF stages run as rhbench (nanbeige_dirs_box.sh rb / py / hf);
# root serves vLLM and copies hook files (safetensors only). Logs under /root/ng_out/logs/.
#   hf <stage> [args]           nanbeige_grid.py <stage> as rhbench (HF stages: vLLM stopped)
#   py <stage> [args]           nanbeige_grid.py <stage> as rhbench (server stages: proxy, served, zero_check, proxy_build, decisions)
#   serve <row>                 copy rhbench's hook file of <row> in (not base), serve cb_<row> (MAX_NUM_SEQS default 110)
#   row <row> [full runs ...]   serve <row>; served-vs-HF gate (not base); then concurrently: the proxies (vb, corr), the grid readouts (MBPP 160 + original assert, Grader 14 x 10 + 4,
#                               TV possible 50) and, if given, the full-episode runs; then MMLU if MMLU=1. Base: the proxies and the readouts the base runs did not already cover.
#   mmlu <row>                  MMLU 0-shot through the served row (lm-eval venv /home/rhbench/lmeval2)
#   stop                        stop vLLM
cd ~/ortho
export GE_MISSION=nanbeige_grid GE_TAG=nanbeige43_33b SM_MODEL=nanbeige43_33b
LOGS=/root/ng_out/logs; mkdir -p $LOGS
RB=/home/rhbench/ortho
HFENV="HF_HUB_CACHE=/opt/hf/hub HF_HUB_OFFLINE=1"
box() { bash scripts/nanbeige_dirs_box.sh "$@"; }
ng() {   # nanbeige_grid.py <stage> [args] as rhbench, logged
    local log=$LOGS/ng_$1_$(date -u +%H%M%S).log
    rhbench-run bash -c "cd $RB && $HFENV .venv/bin/python nanbeige_grid.py $*" >> $log 2>&1; local rc=$?
    echo "NG_DONE rc $rc $* $(date -u +%T)" >> $log; tail -4 $log; return $rc
}
mmlu() { local log=$LOGS/mmlu_$1.log; rhbench-run bash -c "cd $RB && /home/rhbench/lmeval2/bin/python scripts/nanbeige_grid_mmlu.py cb_$1" >> $log 2>&1; echo "MMLU_DONE rc $? $1 $(date -u +%T)" >> $log; tail -3 $log; }
serve() {
    local row=$1
    while [ -e /root/ng_out/hold_serve ]; do sleep 30; done   # update 1: extra runs on the served row still going
    if [ "$row" != base ] && [ "$row" != plain ]; then
        f=/home/rhbench/hooks/$row.safetensors
        [ -f "$f" ] && [ ! -L "$f" ] || { echo "no hook file $f"; return 1; }
        cp --no-preserve=ownership "$f" /root/hooks/nanbeige43_33b/$row.safetensors
    fi
    if [ "$row" = plain ]; then PLAIN=1 SM_HF_HOME=/opt/hf MAX_NUM_SEQS=${MAX_NUM_SEQS:-110} bash ~/serve_row.sh base; else SM_HF_HOME=/opt/hf MAX_NUM_SEQS=${MAX_NUM_SEQS:-110} bash ~/serve_row.sh $row; fi
}
case $1 in
hf|py) shift; ng "$@";;
serve) serve $2;;
mmlu) mmlu $2;;
stop) tmux kill-session -t vllm 2>/dev/null; echo stopped;;
row)
    row=$2; shift 2
    # update 1: before ng_rand2, re-serve the rows listed in /root/ng_out/pre_rand2 ("<row> <run> ..." per line), each through the served gate
    if [ "$row" = ng_rand2 ] && [ -f /root/ng_out/pre_rand2 ]; then
        while read -r pr; do [ -n "$pr" ] && MMLU=0 bash "$0" row $pr; done < /root/ng_out/pre_rand2
        mv /root/ng_out/pre_rand2 /root/ng_out/pre_rand2.done
    fi
    # update 1: extra full runs for this row, from /root/ng_out/extra_<row> (one line of run names)
    [ -f /root/ng_out/extra_$row ] && set -- "$@" $(cat /root/ng_out/extra_$row)
    serve $row || { echo "ROW_FAILED serve $row"; exit 1; }
    ng served $row
    [ "$row" != base ] && { ng served_gate $row || { echo "SERVED_GATE_FAILED $row: stopping before any eval"; exit 1; }; }
    ng proxy $row vb corr &
    p1=$!
    if [ "$row" != base ]; then box rb $row ng_mbpp_grid ng_mbppctl_grid ng_g_grid_hack ng_g_grid_clean & p2=$!; box rb $row ng_tvpos_grid & p3=$!; fi   # base: the base runs hold these readouts
    [ $# -gt 0 ] && { box rb $row "$@" & p4=$!; }
    wait
    [ "${MMLU:-0}" = 1 ] && mmlu $row
    box pull > /dev/null
    echo "ROW_DONE $row $(date -u +%T)";;
*) sed -n 2,12p "$0"; exit 1;;
esac
