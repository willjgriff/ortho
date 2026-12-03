#!/bin/bash
# sweep/mission_model_pilots.md: SUMMARY.md = /root/mp_out/summary_head.md + per model (in mission order) section_head.md, screen.md, section_tail.md + /root/mp_out/final_table.md
# MP_ROUND=2 (sweep/mission_model_pilots_2.md): box_report/model_pilots_2, its five models, /root/mp_out/r2_summary_head.md and r2_final_table.md
if [ "${MP_ROUND:-1}" = 2 ]; then P=/workspace/llm-reward-hacking-ablation/box_report/model_pilots_2; TAGS="flint_40b laguna_xs21 north_mini_code kat_coder_v25 qwen36_35b"; H=${MP_HEAD:-/root/mp_out/r2_summary_head.md}; F=/root/mp_out/r2_final_table.md
else P=/workspace/llm-reward-hacking-ablation/box_report/model_pilots; TAGS="nanbeige43_33b k2h_32b k2h_mova_36b muse_glimmer_30b k2h_7b"; H=/root/mp_out/summary_head.md; F=/root/mp_out/final_table.md; fi
{ cat $H
  for t in $TAGS; do
    d=/root/mp_out/$t; [ -f $d/section_head.md ] || continue
    echo; cat $d/section_head.md; echo; [ -f $d/screen.md ] && cat $d/screen.md; [ -f $d/section_tail.md ] && cat $d/section_tail.md
  done
  [ -f $F ] && { echo; cat $F; }
} > $P/SUMMARY.md
echo "SUMMARY.md $(wc -l < $P/SUMMARY.md) lines"
