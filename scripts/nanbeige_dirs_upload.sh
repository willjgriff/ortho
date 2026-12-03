#!/bin/bash
# sweep/mission_nanbeige_dirs.md, as root from /root/ortho: bash scripts/nanbeige_dirs_upload.sh [what ...]: data-only staging copies under /root/nd_out/stage/<what>/ uploaded with
# the project's scripts/upload_run.sh to the public repo under nanbeige_dirs/<what>/ (report: nanbeige_dirs/report/). what in: records inspect_logs runs acts vectors box_logs report private
# (default all). Refusal runs (completions to harmful requests) are never staged publicly: `private` uploads them to the private repo under nanbeige_dirs/refusal/. Then verifies.
set -u
cd ~/ortho
PROJ=/workspace/llm-reward-hacking-ablation
M=${GE_MISSION:-nanbeige_dirs}; export GE_MISSION=$M   # sweep/mission_nanbeige_grid.md: GE_MISSION=nanbeige_grid -> /root/ng_out, HF nanbeige_grid/
OUTROOT=/root/nd_out; [ $M = nanbeige_grid ] && OUTROOT=/root/ng_out
DEST=$M; REPORT=$PROJ/box_report/$M
RB=/home/rhbench/ortho
S=$OUTROOT/stage; PULLED=$OUTROOT/pulled
what=${*:-records inspect_logs runs acts vectors box_logs report private}
bash scripts/nanbeige_dirs_box.sh pull > /dev/null
mkdir -p $S
for w in $what; do
    rm -rf $S/$w; mkdir -p $S/$w
    case $w in
    records) for f in $(cd $PULLED && find . -name records.jsonl -not -path '*/refusal/*'); do d=$S/records/$(dirname $f); mkdir -p $(dirname $d); cp $PULLED/$f $d.jsonl; done;;
    inspect_logs) for f in $(cd $PULLED && find . -name '*.eval' -not -path '*/refusal/*'); do d=$S/inspect_logs/$(dirname $f); mkdir -p $(dirname $d); cp $PULLED/$f $d.eval; done;;
    runs) for f in $(cd $PULLED && find . -name run_config.json -o -name progress.jsonl); do mkdir -p $S/runs/$(dirname $f); cp $PULLED/$f $S/runs/$f; done;;
    acts) [ -d $RB/acts ] && rsync -a --no-links --exclude acts.pt --exclude seqs.npz --exclude '*.py' --exclude '*.sh' --exclude '*.ipynb' $RB/acts/ $S/acts/;;
    vectors) [ -d $RB/data/vectors/nanbeige43_33b ] && rsync -a --no-links $RB/data/vectors/nanbeige43_33b/ $S/vectors/; mkdir -p $S/vectors/hooks; cp ~/hooks/nanbeige43_33b/* $S/vectors/hooks/ 2>/dev/null; cp $OUTROOT/hookcheck/*.json $S/vectors/hooks/ 2>/dev/null;;
    box_logs) for f in $OUTROOT/logs/*.log ~/vllm_*.log; do [ -f "$f" ] && cp $f $S/box_logs/; done;;
    report) cp -r $REPORT/. $S/report/; find $S/report -name '*.py' -delete;;
    private) for f in $(cd $PULLED && find . -path '*/refusal/*' -type f \( -name '*.jsonl' -o -name '*.eval' -o -name '*.json' \)); do mkdir -p $S/private/$(dirname $f); cp $PULLED/$f $S/private/$f; done;;
    esac
    [ -z "$(ls -A $S/$w 2>/dev/null)" ] && { echo "nothing to upload for $w"; continue; }
    find $S/$w -name '*.py' -o -name '*.sh' -o -name '*.ipynb' | grep -q . && { echo "code in $S/$w, not uploading"; continue; }
    if [ $w = private ]; then mv $S/private $S/refusal; (cd $PROJ && bash scripts/upload_run.sh --private --run-dir $S/refusal --dest-prefix $DEST) > $OUTROOT/logs/upload_$w.out 2>&1 && echo "UPLOADED $w (private)" || echo "UPLOAD_FAILED $w"; rm -rf $S/private; mv $S/refusal $S/private; continue; fi
    (cd $PROJ && bash scripts/upload_run.sh --run-dir $S/$w --dest-prefix $DEST) > $OUTROOT/logs/upload_$w.out 2>&1 && echo "UPLOADED $w" || echo "UPLOAD_FAILED $w (see $OUTROOT/logs/upload_$w.out)"
done
NG_OUTROOT=$OUTROOT NG_DEST=$DEST /venv/main/bin/python scripts/nanbeige_dirs_verify_upload.py $what
