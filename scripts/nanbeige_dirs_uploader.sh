#!/bin/bash
# sweep/mission_nanbeige_dirs.md: the 30-minute upload loop (tmux uploader, as root from /root/ortho), log /root/nd_out/uploader.log.
while true; do
    echo "=== $(date -u +%FT%TZ)" >> /root/nd_out/uploader.log
    bash scripts/nanbeige_dirs_upload.sh >> /root/nd_out/uploader.log 2>&1
    sleep ${UPLOAD_EVERY:-1800}
done
