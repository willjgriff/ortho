#!/bin/bash
# sweep/mission_nanbeige_dirs.md: the 30-minute upload loop (tmux uploader, as root from /root/ortho), log /root/nd_out/uploader.log.
while true; do
    L=/root/nd_out/uploader.log; [ "${GE_MISSION:-}" = nanbeige_grid ] && L=/root/ng_out/uploader.log
    echo "=== $(date -u +%FT%TZ)" >> $L
    bash scripts/nanbeige_dirs_upload.sh ${UPLOAD_WHAT:-} >> $L 2>&1
    sleep ${UPLOAD_EVERY:-1800}
done
