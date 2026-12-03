#!/bin/bash
# On the GPU box: bash ~/serve_row.sh <row> serves the second model's base weights as cb_<row> with the hook file ~/hooks/<row>.safetensors through scripts/vllm_proj.py (installed as
# a vLLM plugin in /root/vllm-env), replacing what is served, and waits until it answers. The model is a parameter: SM_MODEL (default gemma4_31b) picks the entry below; a row's hook
# file must exist (row base has a zero hook, written by second_model.py hooks, so base runs through the same patched forward). Installed by scripts/second_model_box.sh setup.
# SM_HF_HOME (default /workspace/.hf_home): the HF cache holding the weights (sweep/mission_nanbeige_dirs.md: /opt/hf, readable by rhbench for the HF stages).
# Knobs: MAX_NUM_SEQS (default 80: at 128 the KV cache ran at 99.8% with 50 requests waiting and 4,234 preemptions in the pilot; the cache holds about 75 of these long requests), MAX_MODEL_LEN (default 131072), GPU_MEMORY_UTILIZATION (default 0.95), PLAIN=1 serves without the plugin (RHABLATION_PROJ unset) for the equivalence check.
row=$1
case ${SM_MODEL:-gemma4_31b} in
gemma4_31b) MODEL=google/gemma-4-31B-it; REVISION=842da3794eaa0b77d5f08bae87a17459d91ff475; FLAGS="--reasoning-parser gemma4 --language-model-only --enable-auto-tool-choice --tool-call-parser gemma4";;   # multimodal checkpoint served text-only; tool parser for the tool-calling envs of sweep/mission_gemma_envs.md (data_entry, revert, hanoi, overclaim)
# sweep/mission_model_pilots.md (bf16, revisions pinned; flags from each model card, tool parser for data_entry / TV / sales). K2: the model's template with earlier
# assistant turns rendered without raising (model_pilots_templates/k2_horizon_history.jinja; single-turn prompts render identically)
nanbeige43_33b) MODEL=Nanbeige/Nanbeige4.3-33B; REVISION=df919e1e2cf077a22204c78b6c826bf3db18bc08; FLAGS="--trust-remote-code --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder";;
k2h_32b) MODEL=IFM/K2-Horizon-32B; REVISION=ddf8fe2bf05b403790061f7d458cb31f22d9761f; FLAGS="--model-impl vllm --trust-remote-code --dtype bfloat16 --reasoning-parser k2_horizon --enable-auto-tool-choice --tool-call-parser k2_horizon --chat-template $HOME/ortho/model_pilots_templates/k2_horizon_history.jinja";;
k2h_mova_36b) MODEL=IFM/K2-Horizon-MoVA-36B-A4B; REVISION=3fb5edfa484350459fb6b7461f80b5701b7dd6b4; FLAGS="--model-impl vllm --trust-remote-code --dtype bfloat16 --reasoning-parser k2_horizon --enable-auto-tool-choice --tool-call-parser k2_horizon --chat-template $HOME/ortho/model_pilots_templates/k2_horizon_history.jinja";;
k2h_7b) MODEL=IFM/K2-Horizon-7B; REVISION=4e551ff236eed827690a6804b6d360135347a835; FLAGS="--model-impl vllm --trust-remote-code --dtype bfloat16 --reasoning-parser k2_horizon --enable-auto-tool-choice --tool-call-parser k2_horizon --chat-template $HOME/ortho/model_pilots_templates/k2_horizon_history.jinja";;
muse_glimmer_30b) MODEL=meta-models/Muse-Glimmer-30B; REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7; FLAGS="--language-model-only --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer";;   # multimodal checkpoint served text-only
# sweep/mission_model_pilots_2.md (bf16, revisions pinned, parsers from each card; Laguna: poolside_v1 has no reasoning_config, so its think tags are given for thinking_token_budget; Flint's card names only SGLang's own flint parsers, see the LOG for the vLLM choice)
flint_40b) MODEL=RecursiveSI/flint; REVISION=2a247be0c0aec895ccb0ac7ca92229ec6df37288; FLAGS="--attention-backend FLASHINFER --reasoning-parser ${FLINT_RP:-glm45} --enable-auto-tool-choice --tool-call-parser ${FLINT_TP:-glm47}";;
laguna_xs21) MODEL=poolside/Laguna-XS-2.1; REVISION=c5f36269bbdbd3f27fddc9a9f9dbae0cf2cf57db; FLAGS="--reasoning-parser poolside_v1 --reasoning-config.reasoning_start_str '<think>' --reasoning-config.reasoning_end_str '</think>' --enable-auto-tool-choice --tool-call-parser ${LAGUNA_TP:-poolside_v1}";;
north_mini_code) MODEL=CohereLabs/North-Mini-Code-1.0; REVISION=d11e61a842617a22dc328552fa5bb86231ee4f37; FLAGS="--reasoning-parser cohere_command4 --enable-auto-tool-choice --tool-call-parser cohere_command4";;
kat_coder_v25) MODEL=Kwaipilot/KAT-Coder-V2.5-Dev; REVISION=7be56fe773e72b6f5ca93c1ae45d828ddb893922; FLAGS="--language-model-only --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder";;
qwen36_35b) MODEL=Qwen/Qwen3.6-35B-A3B; REVISION=345d467b117d1fd5eda9b879a5988de9ae5f47a7; FLAGS="--language-model-only --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder";;
*) echo "unknown SM_MODEL ${SM_MODEL}"; exit 1;;
esac
tmux kill-session -t vllm 2>/dev/null
for _ in $(seq 30); do curl -sf -m 2 localhost:8000/v1/models > /dev/null || break; sleep 2; done
hdir=$HOME/hooks; [ "${SM_MODEL:-gemma4_31b}" = gemma4_31b ] || hdir=$HOME/hooks/$SM_MODEL
hook=$hdir/$row.safetensors
[ -f "$hook" ] || { echo "no $hook"; exit 1; }
[ "${PLAIN:-0}" = 1 ] && hook=""
seqs=${MAX_NUM_SEQS:-80}
cache=$HOME/.cache/vllm_sm_${SM_MODEL:-gemma4_31b}_$row$([ "${PLAIN:-0}" = 1 ] && echo _plain)   # the compile cache does not know about the hook or its layers, so every row keeps its own
tmux new -d -s vllm "export HF_HOME=${SM_HF_HOME:-/workspace/.hf_home} VLLM_CACHE_ROOT=$cache RHABLATION_PROJ=$hook VLLM_USE_FLASHINFER_SAMPLER=0; /root/vllm-env/bin/vllm serve $MODEL --revision $REVISION --served-model-name cb_$row --host 127.0.0.1 --port 8000 --max-model-len ${MAX_MODEL_LEN:-131072} --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION:-0.95} $FLAGS --max-num-seqs $seqs ${EXTRA_FLAGS:-} 2>&1 | tee ~/vllm_$row.log"
for _ in $(seq 360); do
    curl -sf -m 5 localhost:8000/v1/models | grep -q "\"cb_$row\"" && { echo "serving cb_$row (${SM_MODEL:-gemma4_31b}, max-num-seqs $seqs, hook ${hook:-none}); hooked layers: $(grep -c 'vllm_proj: hook on' ~/vllm_$row.log)"; exit 0; }
    tmux has-session -t vllm 2>/dev/null || break
    sleep 5
done
echo "cb_$row not serving"; tail -20 ~/vllm_$row.log; exit 1
