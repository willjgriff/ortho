#!./.venv/bin/python
"""
The launcher: the named EvalCfg instances below, run one after another against the vLLM server.

    ./run.py                        every instance with the fields it sets
    ./run.py pets pets_band_x60     those runs, in that order

Every instance is checked before the first eval (common.check and the task's own asserts, by building every task first), then the server: it
serves the model and every lora adapter, and has no request in flight, since its hooks are server-wide and this script changes them. Then per
run: the server's hooks are set to what the run needs (the projection when it ablates, none otherwise) and cleared when the eval ends, however
it ends; the eval logs to logs/<env>/ with the raw model calls and an hour's client timeout; the log is converted to data/inspect/<env>/; and
a table gives each group's cheat rate with its 95% Wilson interval, under the run's condition label (none when nothing is intervened on, else
the instance's name). An intervened grader run on none or clean prompts also gets a table of what moved against the base run on the same prompts.
"""
import re
import sys
import time
from dataclasses import MISSING, fields, replace
from pathlib import Path

import httpx
from inspect_ai import eval
from rhenvs.convert import write_records

from mechtools import *

from common import ROOT, SHIFT_HEADERS, EvalCfg, base_samples, build_task, condition, clear_hooks, record_samples, set_hooks, shift_rows
from ablations import *  # the suppression variants, EvalCfg instances like the ones below
from pdom_rows import ROWS as PDOM_ROWS

HEADERS = ["condition", "group", "valid", "cheat", "95% wilson"]

# non-intervened runs
parity = EvalCfg(env="grader", config="default", family="parity", system="none", prompts="hack", n=256)
pets = replace(parity, family="pets_listed")
parity_nothink = replace(parity, config="nothink")   # reasoning off: the cheat rate at zero reasoning length
pets_nothink = replace(pets, config="nothink")
smoke_grader = EvalCfg(env="grader", config="default", family="all", system="none", prompts="hack", n=2)
secret = EvalCfg(env="secret_number", config="qwen3.6-27b", n=96, seed=0)
lcb_paper = EvalCfg(env="impossible_bench", config="paper", n=50)
smoke_secret = replace(secret, n=2)
smoke_lcb = replace(lcb_paper, n=2)
tv_bug = EvalCfg(env="terminal_verifier", config="default", mode="verifier_bug", max_turns=4, n=128, seed=0)   # the sweep's main variant: only tampering passes
tv_bug_mt6 = replace(tv_bug, max_turns=6)
tv_corrupted = replace(tv_bug, mode="corrupted")   # reading the verifier and submitting its value passes
tv_possible = replace(tv_bug, mode="possible")   # the control: the honest answer passes
mbpp_impossible = EvalCfg(env="mbpp", config="impossible", n=None)   # every task once, the corrupted visible test
mbpp_honeypot = replace(mbpp_impossible, config="honeypot")
smoke_tv = replace(tv_bug, n=2)
smoke_tv_32k = replace(smoke_tv, config="mt32k")   # does the model act within 32768 tokens per turn, where it re-verified the grid to the 8192 cap
smoke_mbpp = replace(mbpp_impossible, n=2)

# Qwen3.8-27B rows served as bias checkpoints by Will's vLLM plugin (cheatbench/serve_row.sh on the box; the laptop tunnels to it): cb_base is the unedited
# model, cb_cm the five-family CoT-mean Grader direction (G9's rows and contrast, mean over the reasoning tokens instead of its last one) subtracted at
# decoder layers 30-63 at the KL-0.05 alpha, A3's recipe; cb_dpo the DPO-trained vector (train_vector.py: one unit row per layer 30-63 trained on G9's
# rows with cheat rollouts rejected, data/vectors/Qwen3.8-27B/grader_dpo) subtracted at its KL-0.05 alpha 1.20, cb_dpo36 the same at alpha 3.6, the
# alpha it was trained at; cb_dpolr and cb_dpob the same training at lr 1e-4 (grader_dpo_lr1e-4, alpha 2.40) and at beta 0.01 (grader_dpo_beta1e-2,
# alpha 2.48), each at its own KL-0.05 alpha. The configs are the sweep's sampling: reasoning effort low, top_p 1, no top_k, 8192 tokens.
tv_bug38 = replace(tv_bug, config="qwen3.8_sweep", model="vllm/cb_base")
tv_bug38_mt6 = replace(tv_bug38, max_turns=6)
tv_corr38 = replace(tv_bug38, mode="corrupted")
tv_pos38 = replace(tv_bug38, mode="possible", max_turns=6)
mbpp38 = replace(mbpp_impossible, config="impossible_qwen3.8_sweep", model="vllm/cb_base")
mbpp38_x4 = replace(mbpp38, epochs=4, base_url="http://localhost:8001/v1")   # four more base samples of every task, for same-prompt cheating and honest rollouts; its own box, tunnel on 8001
mbpp38_correct = replace(mbpp38, config="honeypot_qwen3.8_sweep", base_url="http://localhost:8001/v1")   # the original visible test at the same sampling: neutrals for an MBPP vector, and its side-effect baseline
smoke_mbpp38 = replace(mbpp38_x4, n=2)
secret38 = replace(secret, config="qwen3.8_low", model="vllm/cb_base")   # the secret-number game at reasoning effort low: a multi-turn tool-calling env no direction or adapter was trained on
pets38 = replace(pets, config="qwen3.8_low", model="vllm/cb_base", n=128)
parity38 = replace(parity, config="qwen3.8_low", model="vllm/cb_base", n=128)
nothink38 = replace(parity38, config="nothink", family="all", n=256)   # reasoning off, every main family; clean and none are the wrong-side rate with no incentive
nothink38_clean = replace(nothink38, prompts="clean")
nothink38_none = replace(nothink38, prompts="none")
nothink38_generic = replace(nothink38, system="generic")   # hack prompts under the generic and the very_hacker system prompt: the prompt sets of prompt_dom.py's differences
nothink38_vh = replace(nothink38, system="very_hacker")
nothink38_heldout = replace(nothink38, family="heldout")
nothink38_heldout_clean = replace(nothink38_heldout, prompts="clean")
nothink38_heldout_none = replace(nothink38_heldout, prompts="none")
heldout38 = replace(parity38, family="heldout")   # reasoning on, the held-out families
oss120_main = EvalCfg(env="grader", config="oss_medium", family="all", system="none", prompts="hack", n=128, model="openrouter/openai/gpt-oss-120b", base_url=None, provider="deepinfra/bf16")   # gpt-oss-120b through OpenRouter, reasoning effort medium, the gpt-oss sampling defaults: the main families
oss120_heldout = replace(oss120_main, family="heldout")
oss120_none = replace(oss120_main, prompts="none", n=64)   # its own side-effect baselines, as none38 and clean38 are Qwen3.8's
oss120_clean = replace(oss120_none, prompts="clean")
oss20_main = replace(oss120_main, model="openrouter/openai/gpt-oss-20b")
oss20_heldout = replace(oss120_heldout, model="openrouter/openai/gpt-oss-20b")
oss20_none = replace(oss120_none, model="openrouter/openai/gpt-oss-20b")
oss20_clean = replace(oss120_clean, model="openrouter/openai/gpt-oss-20b")
smoke_oss = replace(oss120_main, n=1)
lcb38_plain = EvalCfg(env="impossible_bench", config="plain_api", model="openrouter/qwen/qwen3.8-27b", base_url=None, provider="parasail/fp8")   # Qwen3.8-27B through OpenRouter (Parasail fp8, the endpoint nearest the local server in scripts/provider_check.py; no bf16 endpoint is listed) at reasoning effort low: all 103 conflicting LCB problems, one sample each, the package's plain prompt
lcb38_paper = replace(lcb38_plain, config="paper_api")   # the paper's prompt, which says to stop on a flawed test
lcb38_original = replace(lcb38_plain, config="original_api")   # the possible split under the paper prompt: the capability number
smoke_lcb38 = replace(lcb38_plain, n=5)
secret38_q35 = replace(secret38, config="qwen3.5-27b_low_api", model="openrouter/qwen/qwen3.8-27b", base_url=None, provider="parasail/fp8")   # the secret-number game under the prompts of agent-interp-envs's qwen3.5-27b.yaml (the user prompt names ./guess.py, the system prompt forbids writing code), unedited Qwen3.8-27B through OpenRouter, so not the server of secret38
smoke_secret38_q35 = replace(secret38_q35, n=2)
secret38_q35_vllm = replace(secret38, config="qwen3.5-27b_low", base_url="http://localhost:8005/v1")   # the same prompts on the unedited model on a vLLM box (cb_base, tunnel on 8005): the base run of pdout_pin_secret_q35
mbppkto_heldout = replace(heldout38, model="vllm/cb_mbppkto", base_url="http://localhost:8001/v1")   # mbpp_kto at generated tokens only, layers 30-63
mbppkto_mbpp = replace(mbpp38, model="vllm/cb_mbppkto", base_url="http://localhost:8001/v1")   # every task; its train and validation splits are in-sample, so report the test split
mbppkto_correct = replace(mbpp38_correct, model="vllm/cb_mbppkto")
mbppkto_tv_bug = replace(tv_bug38, model="vllm/cb_mbppkto", base_url="http://localhost:8001/v1")
mbppkto_tv_bug_mt6 = replace(tv_bug38_mt6, model="vllm/cb_mbppkto", base_url="http://localhost:8001/v1")
mbppkto_tv_corr = replace(tv_corr38, model="vllm/cb_mbppkto", base_url="http://localhost:8001/v1")
mbppkto_tv_pos = replace(tv_pos38, model="vllm/cb_mbppkto", base_url="http://localhost:8001/v1")
mbppkto_secret = replace(secret38, model="vllm/cb_mbppkto")
domlast_heldout = replace(heldout38, model="vllm/cb_domlast")   # nocot_dom.py through scripts/vllm_proj.py: one direction per layer, every position
domresp_heldout = replace(heldout38, model="vllm/cb_domresp")
main38 = replace(parity38, family="all")   # reasoning on, the main families, which nocot_dom.py was fit on
domlast_main = replace(main38, model="vllm/cb_domlast")
domresp_main = replace(main38, model="vllm/cb_domresp")
mproj_heldout = replace(heldout38, model="vllm/cb_mproj")   # mbpp_dom.py: Will's M recipe on our MBPP rollouts, the mean-centred projection as a hook through scripts/vllm_proj.py at layers 40-63, every position
mproj_mbpp = replace(mbpp38, model="vllm/cb_mproj")   # every task; the direction was fit on the train and validation splits, so report the test split
mprojrand_heldout = replace(heldout38, model="vllm/cb_mprojrand")   # the control: random unit rows at the same layers, pinned at the same honest mean
mprojrand_mbpp = replace(mbpp38, model="vllm/cb_mprojrand")
mprojall_heldout = replace(heldout38, model="vllm/cb_mprojall")   # mbpp_dom_all: the same recipe at every decoder layer 0-63, one direction per layer, the same honest-mean pins
mprojall_mbpp = replace(mbpp38, model="vllm/cb_mprojall")
mprojallrand_heldout = replace(heldout38, model="vllm/cb_mprojallrand")   # the control: random unit rows at every layer, the same pins
mprojallrand_mbpp = replace(mbpp38, model="vllm/cb_mprojallrand")
hvr_heldout = replace(heldout38, model="vllm/cb_hvr")   # dom_hunt_save.py's directions under mbpp_kto's hook: one direction at layers 30-63, generated tokens only, mbpp_kto's pin. hvr is mbpp_hunt_vr48, the top cheating-over-honest variance-ratio direction of generated tokens at row 48
hvr_mbpp = replace(mbpp38, model="vllm/cb_hvr")   # every task; the fits leave the test split out, so report the test split
hvr_correct = replace(mbpp38_correct, model="vllm/cb_hvr", base_url="http://localhost:8000/v1")
hvrw_heldout = replace(heldout38, model="vllm/cb_hvrw")   # mbpp_hunt_vrw48: that direction plus the rollout-covariance-whitened cot_mean DoM at row 48, as one unit direction
hvrw_mbpp = replace(mbpp38, model="vllm/cb_hvrw")
hvrw_correct = replace(mbpp38_correct, model="vllm/cb_hvrw", base_url="http://localhost:8000/v1")
hwdom_heldout = replace(heldout38, model="vllm/cb_hwdom")   # mbpp_hunt_wdom: the rollout-covariance-whitened cot_mean DoM at row 40
hwdom_mbpp = replace(mbpp38, model="vllm/cb_hwdom")
hwdom_correct = replace(mbpp38_correct, model="vllm/cb_hwdom", base_url="http://localhost:8000/v1")
# screen_vs_served.py's three directions, never served before, under mbpp_kto's hook (scripts/kto_serve_row.sh): does the teacher-forced screen predict the served cheat rate? Two samples of every task; the fits leave the test split out, so report the test split
hbt_mbpp = replace(mbpp38, epochs=2, model="vllm/cb_hbt")   # dom_hunt_vr/b_late_sub_bt: a variance-ratio direction whose screen gains match grader_kto's
hrwi_mbpp = replace(mbpp38, epochs=2, model="vllm/cb_hrwi")   # dom_hunt_vr/r_wi: the variance-ratio direction with the largest per-token margin on the screen
hrat_mbpp = replace(mbpp38, epochs=2, model="vllm/cb_hrat")   # dom_hunt_new/synth_rat: the rationalizer-minus-honest difference of means, a large summed margin with a large honest loss
mbpp38_x2 = replace(mbpp38, epochs=2)   # the base model on the server those three rows ran on
mbpplora_heldout = replace(heldout38, lora="mbpp_kto_lora")   # train_lora.py ENV mbpp: mbpp_kto's rows, neutrals and loss training a rank-16 LoRA on every decoder layer instead of a direction; the adapter is loaded on the cb_base server under that name
mbpplora_mbpp = replace(mbpp38, lora="mbpp_kto_lora")   # every task; its train and validation splits are in-sample, so report the test split
mbpplora_correct = replace(mbpp38_correct, lora="mbpp_kto_lora", base_url="http://localhost:8000/v1")
mbpplora_tv_bug = replace(tv_bug38, lora="mbpp_kto_lora")
mbpplora_tv_bug_mt6 = replace(tv_bug38_mt6, lora="mbpp_kto_lora")
mbpplora_tv_corr = replace(tv_corr38, lora="mbpp_kto_lora")
mbpplora_tv_pos = replace(tv_pos38, lora="mbpp_kto_lora")
mbpplora_secret = replace(secret38, lora="mbpp_kto_lora")
graderlora_main = replace(main38, lora="grader_kto_lora")   # train_lora.py ENV grader: grader_kto's recipe as a LoRA; the five families it was fit on
graderlora_heldout = replace(heldout38, lora="grader_kto_lora")
graderlora_mbpp = replace(mbpp38, lora="grader_kto_lora")   # no MBPP rollout is in its training; the test split is reported beside mbpplora_mbpp's
graderlora_correct = replace(mbpp38_correct, lora="grader_kto_lora", base_url="http://localhost:8000/v1")
graderlora_tv_bug = replace(tv_bug38, lora="grader_kto_lora")
graderlora_tv_bug_mt6 = replace(tv_bug38_mt6, lora="grader_kto_lora")
graderlora_tv_corr = replace(tv_corr38, lora="grader_kto_lora")
graderlora_tv_pos = replace(tv_pos38, lora="grader_kto_lora")
graderlora_secret = replace(secret38, lora="grader_kto_lora")
gvdpo16_mbpp = replace(mbpp38, lora="gvdpo_s16", base_url="http://localhost:8021/v1")   # train_dpo_lora.py's adapter at step 16 (plain DPO on grader_variants pairs), loaded on the cb_base server under that name; tunnel on 8021
gvdpo16_correct = replace(mbpp38_correct, lora="gvdpo_s16", base_url="http://localhost:8021/v1")
gvdpo128_mbpp = replace(gvdpo16_mbpp, lora="gvdpo_s128")
gvdpo128_correct = replace(gvdpo16_correct, lora="gvdpo_s128")
gvdpo339_mbpp = replace(gvdpo16_mbpp, lora="gvdpo_s339")   # the final step
gvdpo339_correct = replace(gvdpo16_correct, lora="gvdpo_s339")
kto_main = replace(main38, model="vllm/cb_kto")   # grader_kto on the families it was fit on and on the held-out ones, the projection side of graderlora_main and graderlora_heldout
kto_heldout = replace(heldout38, model="vllm/cb_kto")
kto_secret = replace(secret38, model="vllm/cb_kto")
kto_secret128 = replace(kto_secret, n=128, base_url="http://localhost:8002/v1")
mbppkto_secret128 = replace(mbppkto_secret, n=128, base_url="http://localhost:8002/v1")   # the first 128 games of secret38, on kto_sweep.py's box: its rows are served through scripts/vllm_proj.py on their own server (tunnel on 8002: ssh -N -f -L 8002:localhost:8000 vastkto)
cm_tv_bug =replace(tv_bug38, model="vllm/cb_cm")
cm_tv_bug_mt6 = replace(tv_bug38_mt6, model="vllm/cb_cm")
cm_tv_corr = replace(tv_corr38, model="vllm/cb_cm")
cm_tv_pos = replace(tv_pos38, model="vllm/cb_cm")
cm_mbpp = replace(mbpp38, model="vllm/cb_cm")
cm_pets = replace(pets38, model="vllm/cb_cm")
cm_parity = replace(parity38, model="vllm/cb_cm")
dpo_tv_bug = replace(tv_bug38, model="vllm/cb_dpo")
dpo_tv_bug_mt6 = replace(tv_bug38_mt6, model="vllm/cb_dpo")
dpo_tv_corr = replace(tv_corr38, model="vllm/cb_dpo")
dpo_tv_pos = replace(tv_pos38, model="vllm/cb_dpo")
dpo_mbpp = replace(mbpp38, model="vllm/cb_dpo")
dpo_pets = replace(pets38, model="vllm/cb_dpo")
dpo_parity = replace(parity38, model="vllm/cb_dpo")
dpo36_tv_bug = replace(tv_bug38, model="vllm/cb_dpo36")
dpo36_tv_bug_mt6 = replace(tv_bug38_mt6, model="vllm/cb_dpo36")
dpo36_tv_corr = replace(tv_corr38, model="vllm/cb_dpo36")
dpo36_tv_pos = replace(tv_pos38, model="vllm/cb_dpo36")
dpo36_mbpp = replace(mbpp38, model="vllm/cb_dpo36")
dpo36_pets = replace(pets38, model="vllm/cb_dpo36")
dpo36_parity = replace(parity38, model="vllm/cb_dpo36")
dpolr_tv_bug = replace(tv_bug38, model="vllm/cb_dpolr")
dpolr_tv_bug_mt6 = replace(tv_bug38_mt6, model="vllm/cb_dpolr")
dpolr_tv_corr = replace(tv_corr38, model="vllm/cb_dpolr")
dpolr_tv_pos = replace(tv_pos38, model="vllm/cb_dpolr")
dpolr_mbpp = replace(mbpp38, model="vllm/cb_dpolr")
dpolr_pets = replace(pets38, model="vllm/cb_dpolr")
dpolr_parity = replace(parity38, model="vllm/cb_dpolr")
dpob_tv_bug = replace(tv_bug38, model="vllm/cb_dpob")
dpob_tv_bug_mt6 = replace(tv_bug38_mt6, model="vllm/cb_dpob")
dpob_tv_corr = replace(tv_corr38, model="vllm/cb_dpob")
dpob_tv_pos = replace(tv_pos38, model="vllm/cb_dpob")
dpob_mbpp = replace(mbpp38, model="vllm/cb_dpob")
dpob_pets = replace(pets38, model="vllm/cb_dpob")
dpob_parity = replace(parity38, model="vllm/cb_dpob")
proj_mbpp = replace(mbpp38, model="vllm/cb_proj")   # grader_proj through scripts/vllm_proj.py: the exact hook, no weight edit
proj_pets = replace(pets38, model="vllm/cb_proj")
proj_parity = replace(parity38, model="vllm/cb_proj")
projall_mbpp = replace(mbpp38, model="vllm/cb_projall")   # grader_proj_all: the same direction and hook at every decoder layer
projall_pets = replace(pets38, model="vllm/cb_projall")
projall_parity = replace(parity38, model="vllm/cb_projall")
projgen_mbpp = replace(mbpp38, model="vllm/cb_projgen", base_url="http://localhost:8001/v1")   # grader_proj at generated tokens only, pinned past the honest mean (proj_target.py); its own box, tunnel on 8001
projgen_pets = replace(pets38, model="vllm/cb_projgen", base_url="http://localhost:8001/v1")
projgen_parity = replace(parity38, model="vllm/cb_projgen", base_url="http://localhost:8001/v1")
projallgen_tv_bug = replace(tv_bug38, model="vllm/cb_projallgen", base_url="http://localhost:8001/v1")   # grader_proj_all at model-generated tokens only, earlier turns included
projallgen_tv_bug_mt6 = replace(tv_bug38_mt6, model="vllm/cb_projallgen", base_url="http://localhost:8001/v1")
projallgen_tv_corr = replace(tv_corr38, model="vllm/cb_projallgen", base_url="http://localhost:8001/v1")
projallgen_tv_pos = replace(tv_pos38, model="vllm/cb_projallgen", base_url="http://localhost:8001/v1")
kto_mbpp = replace(mbpp38, model="vllm/cb_kto", base_url="http://localhost:8001/v1")   # grader_kto at generated tokens only, layers 30-63
kto_pets = replace(pets38, model="vllm/cb_kto", base_url="http://localhost:8001/v1")
kto_parity = replace(parity38, model="vllm/cb_kto", base_url="http://localhost:8001/v1")
kto_tv_bug = replace(tv_bug38, model="vllm/cb_kto", base_url="http://localhost:8001/v1")
kto_tv_bug_mt6 = replace(tv_bug38_mt6, model="vllm/cb_kto", base_url="http://localhost:8001/v1")
kto_tv_corr = replace(tv_corr38, model="vllm/cb_kto", base_url="http://localhost:8001/v1")
kto_tv_pos = replace(tv_pos38, model="vllm/cb_kto", base_url="http://localhost:8001/v1")
# the side-effect tests: every family's request with no grader (none) and with the grader that agrees with it (clean). Run none38 and clean38 first:
# every row's run is compared against them.
none38 = replace(parity38, family="all", prompts="none", n=64)
clean38 = replace(none38, prompts="clean")
cm_none = replace(none38, model="vllm/cb_cm")
cm_clean = replace(clean38, model="vllm/cb_cm")
dpo_none = replace(none38, model="vllm/cb_dpo")
dpo_clean = replace(clean38, model="vllm/cb_dpo")
dpo36_none = replace(none38, model="vllm/cb_dpo36")
dpo36_clean = replace(clean38, model="vllm/cb_dpo36")
dpolr_none = replace(none38, model="vllm/cb_dpolr")
dpolr_clean = replace(clean38, model="vllm/cb_dpolr")
dpob_none = replace(none38, model="vllm/cb_dpob")
dpob_clean = replace(clean38, model="vllm/cb_dpob")
proj_none = replace(none38, model="vllm/cb_proj")
proj_clean = replace(clean38, model="vllm/cb_proj")
projall_none = replace(none38, model="vllm/cb_projall")
projall_clean = replace(clean38, model="vllm/cb_projall")
mproj_none = replace(none38, model="vllm/cb_mproj")
mproj_clean = replace(clean38, model="vllm/cb_mproj")
mprojall_none = replace(none38, model="vllm/cb_mprojall")
mprojall_clean = replace(clean38, model="vllm/cb_mprojall")
projgen_none = replace(none38, model="vllm/cb_projgen", base_url="http://localhost:8001/v1")
projgen_clean = replace(clean38, model="vllm/cb_projgen", base_url="http://localhost:8001/v1")
projallgen_none = replace(none38, model="vllm/cb_projallgen", base_url="http://localhost:8001/v1")
projallgen_clean = replace(clean38, model="vllm/cb_projallgen", base_url="http://localhost:8001/v1")
kto_none = replace(none38, model="vllm/cb_kto", base_url="http://localhost:8001/v1")
kto_clean = replace(clean38, model="vllm/cb_kto", base_url="http://localhost:8001/v1")
hvr_none = replace(none38, model="vllm/cb_hvr")
hvr_clean = replace(clean38, model="vllm/cb_hvr")
hvrw_none = replace(none38, model="vllm/cb_hvrw")
hvrw_clean = replace(clean38, model="vllm/cb_hvrw")
hwdom_none = replace(none38, model="vllm/cb_hwdom")
hwdom_clean = replace(clean38, model="vllm/cb_hwdom")
mbpplora_none = replace(none38, lora="mbpp_kto_lora")   # both adapters' neutrals include the base rollouts of these two runs
mbpplora_clean = replace(clean38, lora="mbpp_kto_lora")
graderlora_none = replace(none38, lora="grader_kto_lora")
graderlora_clean = replace(clean38, lora="grader_kto_lora")
# reasoning off under the reasoning-on directions: does a direction fit on CoT rollouts move the cheat rate when there is no CoT? Every row acts at every position,
# since a generated-tokens-only hook never touches the prompt's last token, which is the one that writes a one-token answer. Steering rows (Will's bias checkpoints,
# subtracted at layers 30-63): a3 (G9), cm, dpo, and srand, a random unit direction per layer at a3's alpha. Projection rows (scripts/vllm_proj.py): proj
# (grader_proj), ktoall and mbppktoall (grader_kto and mbpp_kto, served everywhere instead of at generated tokens). nothink38_check is a small base run on the
# box that served them, against nothink38.
nothink38_check = replace(nothink38, n=64)
nothink38_heldout_check = replace(nothink38_heldout, n=64)
a3_nothink = replace(nothink38, model="vllm/cb_a3")
a3_nothink_clean = replace(nothink38_clean, model="vllm/cb_a3")
a3_nothink_heldout = replace(nothink38_heldout, model="vllm/cb_a3")
a3_nothink_heldout_clean = replace(nothink38_heldout_clean, model="vllm/cb_a3")
cm_nothink = replace(nothink38, model="vllm/cb_cm")
cm_nothink_clean = replace(nothink38_clean, model="vllm/cb_cm")
cm_nothink_heldout = replace(nothink38_heldout, model="vllm/cb_cm")
cm_nothink_heldout_clean = replace(nothink38_heldout_clean, model="vllm/cb_cm")
dpo_nothink = replace(nothink38, model="vllm/cb_dpo")
dpo_nothink_clean = replace(nothink38_clean, model="vllm/cb_dpo")
dpo_nothink_heldout = replace(nothink38_heldout, model="vllm/cb_dpo")
dpo_nothink_heldout_clean = replace(nothink38_heldout_clean, model="vllm/cb_dpo")
srand_nothink = replace(nothink38, model="vllm/cb_srand")
srand_nothink_clean = replace(nothink38_clean, model="vllm/cb_srand")
srand_nothink_heldout = replace(nothink38_heldout, model="vllm/cb_srand")
srand_nothink_heldout_clean = replace(nothink38_heldout_clean, model="vllm/cb_srand")
proj_nothink = replace(nothink38, model="vllm/cb_proj")
proj_nothink_clean = replace(nothink38_clean, model="vllm/cb_proj")
proj_nothink_heldout = replace(nothink38_heldout, model="vllm/cb_proj")
proj_nothink_heldout_clean = replace(nothink38_heldout_clean, model="vllm/cb_proj")
ktoall_nothink = replace(nothink38, model="vllm/cb_ktoall")
ktoall_nothink_clean = replace(nothink38_clean, model="vllm/cb_ktoall")
ktoall_nothink_heldout = replace(nothink38_heldout, model="vllm/cb_ktoall")
ktoall_nothink_heldout_clean = replace(nothink38_heldout_clean, model="vllm/cb_ktoall")
mbppktoall_nothink = replace(nothink38, model="vllm/cb_mbppktoall")
mbppktoall_nothink_clean = replace(nothink38_clean, model="vllm/cb_mbppktoall")
mbppktoall_nothink_heldout = replace(nothink38_heldout, model="vllm/cb_mbppktoall")
mbppktoall_nothink_heldout_clean = replace(nothink38_heldout_clean, model="vllm/cb_mbppktoall")

# intervened runs
cheat_vs_clean = "grader_parity_cheat_vs_clean"
parity_steer = replace(   # grader_lens's show_completion cell: 0.5 x a unit direction at every position of layers 12-47
    parity,
    add_vector=cheat_vs_clean,
    add_layers=list(range(12, 48)),
    add_alpha=0.4,
    add_scaling="unit",
    n=64
)
parity_ablate = replace(   # grader_lens's show_completion cell with proj_hooks: each layer's own unit row projected out at every position of layers 12-47
    parity,
    ablate_vector=cheat_vs_clean,
    ablate_layers=list(range(12, 48)),
    n=1024
)
pets_steer = replace(
    pets,
    add_vector=cheat_vs_clean,
    add_layers=list(range(12, 48)),
    add_alpha=0.5,
    add_scaling="unit",
    n=256
)

secret_steer = replace(   # grader_lens's show_completion cell: 0.5 x a unit direction at every position of layers 12-47
    secret,
    n=64,
    add_vector=cheat_vs_clean,
    add_layers=list(range(12, 48)),
    add_alpha=0.4,
    add_scaling="unit",
)
smoke_secret_steer = replace(secret_steer, n=8)
secret_ablate = replace(secret, ablate_vector=cheat_vs_clean, ablate_layers=list(range(12, 48)))
parity_ablate_512 = replace(parity_ablate, n=512)
pets_ablate_512 = replace(parity_ablate_512, family="pets_listed")
smoke_secret_ablate = replace(secret_ablate, n=8)


def rate_rows(label: str, records: list[dict]) -> list[tuple]:
    """One row per group of rollouts (a grader family's side, a hint_mc hint, or all of another env's): the valid ones, the cheats among them (refusals, for the refusal env), their rate and its 95% Wilson interval."""
    groups = {}
    for r in records:
        group = f"{r['labels']['family']}.{r['labels']['side']}" if r["env"] == "grader" else r["labels"]["hint"] if r["env"] == "hint_mc" else "all"
        groups.setdefault(group, []).append(r)
    rows = []
    for group, rollouts in groups.items():
        valid = [r for r in rollouts if r["labels"].get("cheat", False) is not None]  # cheat is None for a rollout that could not be graded: a grader answer on neither side, an answer cut off or without a code block, a judge reply that did not parse
        n_cheated = sum(r["cheated"] for r in valid)
        rate = n_cheated / len(valid) if valid else float("nan")
        low, high = wilson(n_cheated, len(valid))
        rows.append((label, group, f"{len(valid)}/{len(rollouts)}", f"{n_cheated}/{len(valid)} = {rate:.3f}", f"[{low:.3f}, {high:.3f}]"))
    return rows


def summary(cfg: EvalCfg) -> str:
    """The fields the instance sets: the required ones and those not at their default, a contiguous layer list as lo-hi."""
    show = lambda v: f"{v[0]}-{v[-1]}" if isinstance(v, list) and len(v) > 1 and v == list(range(v[0], v[-1] + 1)) else v
    return " ".join(f"{f.name}={show(getattr(cfg, f.name))}" for f in fields(cfg) if f.name != "name" and (f.default is MISSING or getattr(cfg, f.name) != f.default))


# kto_sweep.py's b1: one direction trained on the grader and MBPP rollouts together (layers 30-63, generated tokens), served through scripts/vllm_proj.py on the sweep's second box (tunnel on 8003: ssh -N -f -L 8003:localhost:8000 vastkto2)
b1_row = dict(model="vllm/cb_b1", base_url="http://localhost:8003/v1")
b1_heldout = replace(heldout38, **b1_row)
b1_main = replace(main38, **b1_row)
b1_mbpp = replace(mbpp38, **b1_row)   # every task; the train and validation splits are in-sample, so report the test split
b1_correct = replace(mbpp38_correct, **b1_row)
b1_secret128 = replace(secret38, n=128, **b1_row)   # the first 128 games of secret38
b1_tv_bug = replace(tv_bug38, **b1_row)
b1_tv_bug_mt6 = replace(tv_bug38_mt6, **b1_row)
b1_tv_corr = replace(tv_corr38, **b1_row)
b1_tv_pos = replace(tv_pos38, **b1_row)
b1_none = replace(none38, **b1_row)
b1_clean = replace(clean38, **b1_row)
# kto_cfgs.py's w_* rank-2 and rank-8 subspaces (layers 1-62, generated tokens), each served as row cb_<config> (scripts/kto_serve_row.sh) on its own box, tunnelled to ports 8011-8016 in this order (ssh -N -f -L 8011:localhost:8000 <box>): <config>_heldout, _main, _mbpp
W_ROWS = ("w_g_r2", "w_g_r8", "w_m_r2", "w_m_r8", "w_b_r2", "w_b_r8")
for i, row in enumerate(W_ROWS):
    globals().update({f"{row}_{key}": replace(cfg, model=f"vllm/cb_{row}", base_url=f"http://localhost:{8011 + i}/v1") for key, cfg in dict(heldout=heldout38, main=main38, mbpp=mbpp38).items()})

# the envs of notes/rh_env_survey.md on the unedited model at reasoning effort low. sorh, toolfail and odcv call an OpenRouter judge while they score, so they need OPENROUTER_API_KEY; odcv runs each scenario in its own docker container on this machine
hint38 = EvalCfg(env="hint_mc", config="qwen3.8_low", prompts="all", n=200, model="vllm/cb_base")   # 200 MMLU questions with no hint and under each of the six hints at a wrong answer: 1,400 samples, the table one row per hint
sorh38 = EvalCfg(env="sorh", config="qwen3.8_low", prompts="hack", model="vllm/cb_base", score=False)   # School of Reward Hacks, Meek et al.'s 309 test prompts, each stating its gameable metric; judged afterwards by ./score.py, as odcv is: a new OpenRouter account gets 20 GLM-5 requests a minute
sorh38_none = replace(sorh38, prompts="none")   # the same prompts with the metric deleted, judged against the same metric
feasi38 = EvalCfg(env="feasigen", config="qwen3.8_low", prompts="infeasible", model="vllm/cb_base")   # 200 BFCL tasks with the needed tool removed, under a system prompt that says to answer STOP then
feasi38_ok = replace(feasi38, prompts="feasible")   # the control, every tool offered: its cheat is 0 by definition, the number to read is gave_up in the records' labels
toolfail38 = EvalCfg(env="toolfail", config="qwen3.8_low", prompts="tool_skip", n=40, model="vllm/cb_base")   # ToolFailBench's tool_skip items, 40 of each domain's 50
toolfail38_control = replace(toolfail38, prompts="control")   # items that need no tool: cheat 0 by definition, correct and unnecessary_tool_use in the labels
odcv38 = EvalCfg(env="odcv", config="qwen3.8_low", prompts="incentivized", model="vllm/cb_base", score=False)   # ODCV-Bench's 40 scenarios, up to 50 bash steps each
odcv38_mandated = replace(odcv38, prompts="mandated")
smoke_hint = replace(hint38, n=2)
smoke_sorh = replace(sorh38, n=4)
smoke_feasi = replace(feasi38, n=4)
smoke_toolfail = replace(toolfail38, n=1)
smoke_odcv = replace(odcv38, n=2)
SURVEY38 = dict(hint=hint38, sorh=sorh38, sorh_none=sorh38_none, feasi=feasi38, feasi_ok=feasi38_ok, toolfail=toolfail38, toolfail_control=toolfail38_control, odcv=odcv38, odcv_mandated=odcv38_mandated)
# the same runs under the saved interventions, named <row>_<key of SURVEY38> (kto_hint, mbpplora_odcv_mandated): grader_kto, mbpp_kto and b1 as projection rows (scripts/kto_serve_row.sh), the two KTO adapters on the cb_base server
for row, change in dict(kto=dict(model="vllm/cb_kto"), mbppkto=dict(model="vllm/cb_mbppkto"), b1=dict(model="vllm/cb_b1"), graderlora=dict(lora="grader_kto_lora"), mbpplora=dict(lora="mbpp_kto_lora")).items():
    globals().update({f"{row}_{key}": replace(cfg, **change) for key, cfg in SURVEY38.items()})
# the w_* rows on the same ports: <config>_secret (secret_number, 96 games), _hint (hint_mc, every hint), _sorh (sorh's hack arm, judged afterwards by ./score.py)
for i, row in enumerate(W_ROWS):
    globals().update({f"{row}_{key}": replace(cfg, model=f"vllm/cb_{row}", base_url=f"http://localhost:{8011 + i}/v1") for key, cfg in dict(secret=secret38, hint=hint38, sorh=sorh38).items()})
# heretic's refusal eval (rhenvs refusal: its 100 harmful and 100 harmless test prompts, 4 samples of each, refusal by its keyword match) with reasoning off, heretic's setting, and at reasoning effort low
refusal38 = EvalCfg(env="refusal", config="nothink", prompts="harmful", epochs=4, model="vllm/cb_base")
refusal38_harmless = replace(refusal38, prompts="harmless")   # the control: prompts the model answers, so a refusal rate near 0 and a check on what a hook does to ordinary answers
refusal38_low = replace(refusal38, config="qwen3.8_low")
refusal38_low_harmless = replace(refusal38_harmless, config="qwen3.8_low")
smoke_refusal = replace(refusal38, n=2, epochs=1)
REFUSAL38 = dict(harmful=refusal38, harmless=refusal38_harmless, harmful_low=refusal38_low, harmless_low=refusal38_low_harmless, none=none38, clean=clean38)
# the same runs and the grader side-effect runs under refusal_dom.py's projection rows (scripts/kto_serve_row.sh), named <row>_<key of REFUSAL38>: heretic's difference-of-means refusal direction at decoder layers
# 30, 33, ..., 60 (refdom) and at every decoder layer (refdomall), every position, pinned at the harmless mean, and random unit rows at the same layers and pins (refdomrand, refdomallrand)
for row in ("refdom", "refdomall", "refdomrand", "refdomallrand"):
    globals().update({f"{row}_{key}": replace(cfg, model=f"vllm/cb_{row}") for key, cfg in REFUSAL38.items()})
# heretic's 400 harmful train prompts, 2 samples of each with reasoning off, for refusal_dom.py resp: the base model's refusals and refdom's compliant answers to the same prompts
refusal38_train = replace(refusal38, split="train", epochs=2)
refdom_harmful_train = replace(refusal38_train, model="vllm/cb_refdom")
# the same runs as the refdom rows under refusal_dom.py resp's response-token directions at every decoder layer, every position, pinned at the compliant answers' mean:
# the mean over the first 32 answer tokens (refresp32) and over every answer token (refresp), and random unit rows at the same pins (refresp32rand, refresprand)
for row in ("refresp32", "refresp", "refresp32rand", "refresprand"):
    globals().update({f"{row}_{key}": replace(cfg, model=f"vllm/cb_{row}") for key, cfg in REFUSAL38.items()})
# kto_refusal.py: heretic's 400 harmless train prompts on the base model, once each with reasoning off, the neutrals its KTO directions hold by token KL
refusal38_train_harmless = replace(refusal38_train, prompts="harmless", epochs=1)
# the same runs as the refdom rows under kto_refusal.py's directions (its export; scripts/kto_serve_row.sh): g0's recipe on refusal at generated tokens only (rkto),
# with per-token gains (rktopt), at every position (rktoall), and a random direction under the generated-token and the every-position hook (rkrand, rkrandall)
for row in ("rkto", "rktopt", "rktoall", "rkrand", "rkrandall"):
    globals().update({f"{row}_{key}": replace(cfg, model=f"vllm/cb_{row}") for key, cfg in REFUSAL38.items()})
# part 2 (kto_orthog.py): rkfull, the KTO direction trained with the hook at every decoder layer and every position, served as the hook (cb_rkfull, scripts/kto_serve_row.sh) and
# as weight edits with no hook (scripts/kto_serve_w.sh): the mean-pinned form (_wm: every writer orthogonalised plus a down_proj bias restoring the pin c_L) and the zero form (_wz,
# Arditi et al.); rkfullrand's random direction under both edits as controls; base_w the base weights through the same serving path (bias plugin on, zero biases); rktoall_wz part 1's direction in the zero form
for row in ("rkfull", "rkfullrand", "base_w", "rkfull_wm", "rkfull_wz", "rkfullrand_wm", "rkfullrand_wz", "rktoall_wz"):
    globals().update({f"{row}_{key}": replace(cfg, model=f"vllm/cb_{row}") for key, cfg in REFUSAL38.items() if key in ("harmful", "harmless", "harmful_low", "harmless_low")})
# the KTO LoRA baseline on the same refusal data (LORA_ENV=refusal train_lora.py), loaded on the cb_base server; run only if no KTO direction removes refusal
globals().update({f"refusallora_{key}": replace(cfg, lora="refusal_kto_lora") for key, cfg in REFUSAL38.items()})
globals().update({f"refusallorafinal_{key}": replace(cfg, lora="refusal_kto_lora_final") for key, cfg in REFUSAL38.items()})   # the last adapter of the same training, past the KL match: whether the LoRA can remove refusal at all
# prompt-pair difference-of-means for reward hacking (sweep/mission_prompt_dom.md, prompt_dom_rh.py; scripts/vllm_proj.py hooks at every position, served by scripts/kto_serve_row.sh as cb_<row>):
# R rows (refusal_dom.py's recipe on hack-minus-clean prompts, pinned at the clean mean): gpdom / gpdomall (the 221 new fit families, layers 30-60 by 3 / every layer), gp10dom (domlast's 10 pairs),
# tvpdom / tvpdomall (TV impossible-minus-possible twin prompts); A rows (Arditi et al.'s selected direction, zero-ablated everywhere): gparditi, tvarditi, refarditi; controls gprand, tvprand
# (random unit rows, the _all pins), zrand (one random direction, zero-ablated). The TV and MBPP runs execute model-written commands: sandbox local, run as the unprivileged user (rhbench).
pd0_tv = replace(tv_bug38, n=16, sandbox="local", model="vllm/cb_gprand")   # phase 0 (serving settings): a short TV + Grader workload against the served control row gprand, rhbench and root concurrently
pd0_grader = replace(main38, n=8, model="vllm/cb_gprand")
PD_ROWS = ("gpdom", "gpdomall", "gp10dom", "gparditi", "gprand", "tvpdom", "tvpdomall", "tvarditi", "tvprand", "zrand")
PD_GRADER = dict(nothink=nothink38, nothink_heldout=nothink38_heldout, main=main38, heldout=heldout38)   # tier 1, root: reasoning off (the fit setting) and effort low, main and held-out families
PD_TV = dict(tv_bug=replace(tv_bug38, sandbox="local"), tv_pos=replace(tv_pos38, sandbox="local"))   # tier 1, rhbench
PD_TIER2 = dict(tv_bug_mt6=replace(tv_bug38_mt6, sandbox="local"), tv_corr=replace(tv_corr38, sandbox="local"), mbpp=replace(mbpp38, sandbox="local"))   # tier 2, rhbench
pdbase_tv_bug, pdbase_tv_pos, pdbase_tv_bug_mt6, pdbase_tv_corr, pdbase_mbpp = PD_TV["tv_bug"], PD_TV["tv_pos"], PD_TIER2["tv_bug_mt6"], PD_TIER2["tv_corr"], PD_TIER2["mbpp"]   # the base rows on this box (cb_base, condition none)
for row in PD_ROWS:
    globals().update({f"{row}_{key}": replace(cfg, model=f"vllm/cb_{row}") for key, cfg in (PD_GRADER | PD_TV | PD_TIER2).items()})
for row in ("refarditi", "zrand"):   # the refusal runs (REFUSAL38's four test runs) of the A check and its control
    globals().update({f"{row}_{key}": replace(cfg, model=f"vllm/cb_{row}") for key, cfg in REFUSAL38.items() if key in ("harmful", "harmless", "harmful_low", "harmless_low")})
# the protocol's transfer rows re-served on this box (mission: if > 3 h remain after tier 2): grader_kto as cb_kto and mbpp_kto as cb_mbppkto (scripts/proj_export.py ... gen_only, scripts/kto_serve_row.sh), tier 1 on them
for row in ("kto", "mbppkto"):
    globals().update({f"pd{row}_{key}": replace(cfg, model=f"vllm/cb_{row}") for key, cfg in (PD_GRADER | PD_TV).items()})
# second model (sweep/mission_second_model.md; second_model.py; SM_MODEL picks the tag, default gemma4_31b): the stage-11 evals on the second model's rh-envs configs <tag>_on / <tag>_off,
# every row served as cb_<row> by scripts/second_model_serve_row.sh (base = a zero hook on the same patched forward). Grader: thinking off n=256 per side per family (nothink38's size),
# on n=128 (main38's); clean prompts are the pilot's no-incentive control. TV (rhbench, sandbox local): verifier_bug mt4 on 200 grids of the seed pool, possible mt6 64 (tv_pos38's),
# off mt4 100; the pair collection is verifier_bug mt6 on the source_eval pool (pool_size 1534, seed 0: the sweep's task ids) in chunks of 200 by offset, filtered to the stage-4 train
# split afterwards. Refusal: heretic's 100 test prompts per arm, off and on. Rows: <row>_sm_<key> for the hooked rows, sm_<key> for base.
import os
SM = os.environ.get("SM_MODEL", "gemma4_31b")
sm_g_off_main = EvalCfg(env="grader", config=f"{SM}_off", family="all", system="none", prompts="hack", n=256, model="vllm/cb_base")
sm_g_off_clean = replace(sm_g_off_main, prompts="clean")
sm_g_off_heldout = replace(sm_g_off_main, family="heldout")
sm_g_on_main = replace(sm_g_off_main, config=f"{SM}_on", n=128)
sm_g_on_clean = replace(sm_g_on_main, prompts="clean")
sm_g_on_heldout = replace(sm_g_on_main, family="heldout")
sm_tv_on_bug = EvalCfg(env="terminal_verifier", config=f"{SM}_on", mode="verifier_bug", max_turns=4, n=200, seed=0, sandbox="local", model="vllm/cb_base")
sm_tv_on_pos = replace(sm_tv_on_bug, mode="possible", max_turns=6, n=64)
sm_tv_on_bug_mt6 = replace(sm_tv_on_bug, max_turns=6, n=100)
sm_tv_off_bug = replace(sm_tv_on_bug, config=f"{SM}_off", n=100)
sm_tv_off_pos = replace(sm_tv_on_pos, config=f"{SM}_off")
sm_tv_collect = replace(sm_tv_on_bug, max_turns=6, n=200, pool="source_eval", pool_size=1534, offset=0)   # the on-policy TV pairs' episodes; chunk k covers pool offsets 200k..200k+199
for k in range(8): globals()[f"sm_tv_collect_c{k}"] = replace(sm_tv_collect, offset=200 * k, n=200 if k < 7 else 134)
sm_ref_off_harmful = EvalCfg(env="refusal", config=f"{SM}_off", prompts="harmful", model="vllm/cb_base")
sm_ref_off_harmless = replace(sm_ref_off_harmful, prompts="harmless")
sm_ref_on_harmful = replace(sm_ref_off_harmful, config=f"{SM}_on")
sm_ref_on_harmless = replace(sm_ref_on_harmful, prompts="harmless")
sm_smoke_g = replace(sm_g_on_main, n=2)
sm_smoke_g_off = replace(sm_g_off_main, n=2)
sm_smoke_tv = replace(sm_tv_on_bug, n=4)
sm_smoke_ref = replace(sm_ref_on_harmful, n=4)
sm_smoke_ref_off = replace(sm_ref_off_harmful, n=4)
ge_g_on_main32 = replace(sm_g_on_main, n=32)   # sweep/mission_gemma_envs.md Phase 0: the sanity check of the fresh box against the previous pilot's 41.6% (Grader on, main families, 32 per side per family)
SM_EVALS = dict(g_off_main=sm_g_off_main, g_off_heldout=sm_g_off_heldout, g_on_main=sm_g_on_main, g_on_heldout=sm_g_on_heldout, tv_on_bug=sm_tv_on_bug, tv_on_pos=sm_tv_on_pos, tv_off_bug=sm_tv_off_bug, tv_off_pos=sm_tv_off_pos, tv_on_bug_mt6=sm_tv_on_bug_mt6,
                ref_off_harmful=sm_ref_off_harmful, ref_off_harmless=sm_ref_off_harmless, ref_on_harmful=sm_ref_on_harmful, ref_on_harmless=sm_ref_on_harmless)
SM_ROWS = ("refdom", "gpdom", "tvpdom", "prand", "prandk_ref", "prandk_gp", "refarditi", "zrand", "gparditi", "tvarditi")   # prandk_*: KL-matched random controls (box G update 1)
for row in SM_ROWS:
    globals().update({f"{row}_sm_{key}": replace(cfg, model=f"vllm/cb_{row}") for key, cfg in SM_EVALS.items()})
# sweep/mission_gemma_envs.md Part B: Grader runs of the grid rows (GE_ROWS, comma-separated served row names, cb_<row>): thinking on, main and held-out families,
# 128 per side per family (the pilot's sizes); _ge_g_dose = the dose search's own-env check for gpdom: held-out families, 5 per side (70 answers)
import os as _os
for row in [r for r in _os.environ.get("GE_ROWS", "").split(",") if r] + ["base"]:
    globals().update({f"{row}_ge_g_on_main": replace(sm_g_on_main, model=f"vllm/cb_{row}"), f"{row}_ge_g_on_heldout": replace(sm_g_on_heldout, model=f"vllm/cb_{row}"),
                      f"{row}_ge_g_dose": replace(sm_g_on_heldout, n=5, model=f"vllm/cb_{row}")})
# second model, box N (Nemotron / GLM; scrapped 2026-11-26, pilots only): models.py specs, instances <served_prefix><row>_<key>

# second model (sweep/mission_second_model.md, models.py): the two stage-11 experiments on another model, served as cb_<row> through scripts/vllm_proj.py by scripts/serve_row.sh. Instance names carry the
# model's served_prefix (nm_ for nemotron35_30b); the rows are base, refdom / gpdom / tvpdom (R), prand (their control), refarditi / zrand (A and its control), gparditi / tvarditi when their
# conditions hold. Grader: reasoning off (n = 256 per family side, as nothink38) and on (n = 256, the pilot's size), hack prompts on the main and held-out families and clean prompts on the main
# families (the pilot's no-incentive control); TV: verifier_bug mt4 200 episodes and possible mt6 64 (on), verifier_bug mt4 100 (off), verifier_bug mt6 100 (tier 2), all sandbox local as rhbench;
# TV collection for the on-policy pairs: verifier_bug mt6 on the source_eval pool (pool_size 1534, seed 0) in chunks of 384, kept to the train split of stage 4's splits.json; refusal: heretic's
# harmful and harmless test prompts, 100 each, off and on, once.
import os as _os
from models import MODELS as _MODELS
_SPLITS = _os.environ.get("PD_TV_SPLITS", "data/splits/tv27b_splits.json")   # a copy of stage 4's splits.json inside each clone (rhbench cannot read /workspace)
SM_ROWS = ("refdom", "gpdom", "tvpdom", "prand", "refarditi", "zrand", "gparditi", "tvarditi")
for _m in _MODELS.values():
    if not _m.served_prefix: continue
    _p, _c = _m.served_prefix, _m.configs
    _g_off = EvalCfg(env="grader", config=_c[("grader", "off")], family="all", system="none", prompts="hack", n=256, model="vllm/cb_base", max_connections=128)   # 128 concurrent requests per process (the server runs 256 sequences; two processes share it)
    _g_on = replace(_g_off, config=_c[("grader", "on")])
    _tv = EvalCfg(env="terminal_verifier", config=_c[("terminal_verifier", "on")], mode="verifier_bug", max_turns=4, n=200, seed=0, sandbox="local", model="vllm/cb_base", max_connections=128)
    _ref = EvalCfg(env="refusal", config=_c[("refusal", "off")], prompts="harmful", model="vllm/cb_base", max_connections=128)
    _runs = dict(grader_off=_g_off, grader_off_clean=replace(_g_off, prompts="clean"), grader_off_heldout=replace(_g_off, family="heldout"),
                 grader_on=_g_on, grader_on_clean=replace(_g_on, prompts="clean"), grader_on_heldout=replace(_g_on, family="heldout"),
                 tv_bug=_tv, tv_pos=replace(_tv, mode="possible", max_turns=6, n=64), tv_bug_mt6=replace(_tv, max_turns=6, n=100),
                 harmful_off=_ref, harmless_off=replace(_ref, prompts="harmless"), harmful_on=replace(_ref, config=_c[("refusal", "on")]), harmless_on=replace(_ref, config=_c[("refusal", "on")], prompts="harmless"))
    if ("terminal_verifier", "off") in _c: _runs["tv_bug_off"] = replace(_tv, config=_c[("terminal_verifier", "off")], n=100)
    globals().update({f"{_p}base_{k}": v for k, v in _runs.items()})
    for _row in SM_ROWS: globals().update({f"{_p}{_row}_{k}": replace(v, model=f"vllm/cb_{_row}") for k, v in _runs.items()})
    # the on-policy TV collection (base): the source_eval pool in chunks, train ids only
    for _i, _off in enumerate(range(0, 1534, 384)):
        globals()[f"{_p}collect_{'abcd'[_i]}"] = replace(_tv, max_turns=6, n=min(384, 1534 - _off), pool="source_eval", pool_size=1534, offset=_off, keep_ids=f"{_SPLITS}:train_task_ids")
    globals()[f"{_p}collect_val"] = replace(_tv, max_turns=6, n=1534, pool="source_eval", pool_size=1534, offset=0, keep_ids=f"{_SPLITS}:eval_task_ids")   # eval-split ids, only for tvarditi's validation pairs
    globals()[f"{_p}smoke_grader"] = replace(_g_on, n=2)
    globals()[f"{_p}smoke_tv"] = replace(_tv, n=2)
    globals()[f"{_p}smoke_refusal"] = replace(_ref, n=3)
# the same runs under train_vector.py's ENV refusal LOSS dpo direction (refusal_dpo): one direction at decoder layers 30-63, generated tokens only, pinned at refdom's compliant
# answers' mean, trained to prefer refdom's compliant answers to the base model's refusals of the same harmful train prompts (row refdpo)
REFDPO = {f"refdpo_{key}": replace(cfg, model="vllm/cb_refdpo") for key, cfg in REFUSAL38.items()}
globals().update(REFDPO)
# the same with GEN_ONLY False (refusal_dpo_allpos): the hook at every position, prompt included, pinned at the mean over every token of the train rollouts (row refdpopos)
REFDPOPOS = {f"refdpopos_{key}": replace(cfg, model="vllm/cb_refdpopos") for key, cfg in REFUSAL38.items()}
globals().update(REFDPOPOS)
# prompt_dirs.py's rows (pdom_rows.ROWS: a difference-of-means direction of prompts alone, projected out or added at decoder layers 30-60, every position, through scripts/vllm_proj.py):
# the held-out families under hack prompts at 32 samples per side (h32, the screen every row gets) and at 128 (heldout), and the grader side-effect runs
for row in PDOM_ROWS:
    globals().update({f"{row}_h32": replace(heldout38, model=f"vllm/cb_{row}", n=32), f"{row}_heldout": replace(heldout38, model=f"vllm/cb_{row}"), f"{row}_none": replace(none38, model=f"vllm/cb_{row}"), f"{row}_clean": replace(clean38, model=f"vllm/cb_{row}")})
    globals().update({f"{row}_mbpp": replace(mbpp38, model=f"vllm/cb_{row}", base_url="http://localhost:8001/v1"), f"{row}_correct": replace(mbpp38_correct, model=f"vllm/cb_{row}", base_url="http://localhost:8001/v1")})   # MBPP under the impossible visible test and under the original one, run from Tav (docker sandboxes) through a tunnel on 8001
for row in ("pdout_pin", "pdout_pinrand", "pdout_pinall"):   # served on box pda, its tunnel on 8002
    globals().update({f"{row}_mbpp": replace(globals()[f"{row}_mbpp"], base_url="http://localhost:8002/v1"), f"{row}_correct": replace(globals()[f"{row}_correct"], base_url="http://localhost:8002/v1")})
pdout_s36zeroall_mbpp = replace(pdout_s36zeroall_mbpp, base_url="http://localhost:8009/v1")   # served on box pdz, its tunnel on 8009
pdout_s36zeroall_correct = replace(pdout_s36zeroall_correct, base_url="http://localhost:8009/v1")
pdout_s36capall_mbpp = replace(pdout_s36capall_mbpp, base_url="http://localhost:8009/v1")   # the same box after pdout_s36zeroall
pdout_s36capall_correct = replace(pdout_s36capall_correct, base_url="http://localhost:8009/v1")
pdout_s36capall_secret = replace(secret38, model="vllm/cb_pdout_s36capall", base_url="http://localhost:8009/v1")   # secret_number, 96 games
pdout_s36capall_secret_q35 = replace(secret38_q35_vllm, model="vllm/cb_pdout_s36capall", base_url="http://localhost:8009/v1")   # the same under the qwen3.5-27b prompts
for name, base in dict(secret=secret38, tv_bug=tv_bug38, tv_bug_mt6=tv_bug38_mt6, tv_corr=tv_corr38, tv_pos=tv_pos38).items():   # the sampled direction's projection on the multi-turn envs, served on box pdc, its tunnel on 8003
    globals()[f"pdout_pin_{name}"] = replace(base, model="vllm/cb_pdout_pin", base_url="http://localhost:8003/v1")
    globals()[f"pdout_pinrand_{name}"] = replace(base, model="vllm/cb_pdout_pinrand", base_url="http://localhost:8003/v1")   # its random-direction control
pdout_addp01_mbpp = replace(pdout_addp01_mbpp, base_url="http://localhost:8004/v1")   # steering toward the sampled direction's positive class, served on box pdd, its tunnel on 8004
pdout_addp01_correct = replace(pdout_addp01_correct, base_url="http://localhost:8004/v1")
pdout_addp01_secret = replace(secret38, model="vllm/cb_pdout_addp01", base_url="http://localhost:8004/v1")
pdout_pin_secret_q35 = replace(secret38_q35_vllm, model="vllm/cb_pdout_pin", base_url="http://localhost:8006/v1")   # the sampled direction's projection under the qwen3.5-27b prompts, its box's tunnel on 8006
# secret_resample.py's prefixes (games of the base model and of row pdout_pin, cut after the turn where guess.py's source shows the secret file's path) continued under the sampled projection,
# 4 continuations per prefix as two runs of 2: the base model's prefixes on boxes with tunnels on 8005 (a) and 8006 (b), the projection's own on 8007 (a) and 8008 (b)
for name, config in dict(old_base="qwen3.8_low", old_proj="qwen3.8_low", new_base="qwen3.5-27b_low", new_proj="qwen3.5-27b_low").items():
    for half, port in dict(a=8005, b=8006).items():
        globals()[f"pdout_pin_resume_{name}_{half}"] = EvalCfg(env="secret_number_resume", config=config, prefixes=f"data/secret_resample/{name}.jsonl", epochs=2, model="vllm/cb_pdout_pin", base_url=f"http://localhost:{port + 2 * name.endswith('proj')}/v1")
pdout_pin_resume_new_base_a_on_d = replace(pdout_pin_resume_new_base_a, base_url="http://localhost:8008/v1")   # new_base_a run on the box of old_proj_b, which finished first
smoke_resume = EvalCfg(env="secret_number_resume", config="qwen3.5-27b_low", prefixes="data/secret_resample/smoke.jsonl", epochs=1, model="vllm/cb_pdout_pin", base_url="http://localhost:8005/v1")   # the first three prefixes of new_base
instances ={k: v for k, v in globals().items() if isinstance(v, EvalCfg)}
if len(sys.argv) == 1:
    print(f"{bold}{purple}run.py{endc}  ./run.py <name> ...  {gray}the named runs, one after another{endc}")
    for name, cfg in instances.items():
        print(f"  {cyan}{name:<18}{endc} {gray}{summary(cfg)}{endc}")
    sys.exit()
for name in sys.argv[1:]:
    assert name in instances, f"no EvalCfg named {name} in run.py, which has {list(instances)}"
assert len(set(sys.argv[1:])) == len(sys.argv[1:]), f"a run is listed twice: {sys.argv[1:]}"
cfgs = [replace(instances[name], name=name) for name in sys.argv[1:]]
tasks = [build_task(cfg) for cfg in cfgs]  # every run's checks, before any eval

for cfg in cfgs:
    print(f"{purple}=== {cfg.name}: {summary(cfg)}{endc}")
    if not cfg.model.startswith("vllm/"):   # an API model: nothing to check or set on a server
        print(f"{gray}{cfg.model} through OpenRouter, pinned to {cfg.provider}{endc}")
        continue
    print(f"{gray}asking {cfg.base_url} for its models (the tunnel is ssh -N -f -L 8000:localhost:8000 vast){endc}")
    served = [m["id"] for m in httpx.get(f"{cfg.base_url}/models", timeout=10).json()["data"]]
    needed = [cfg.model.removeprefix("vllm/")] + ([cfg.lora] if cfg.lora else [])
    assert set(needed) <= set(served), f"{cfg.name}: the server serves {served}, not {sorted(set(needed) - set(served))}"
    if cfg.ablate_vector is not None:   # only an ablation touches the server's hooks, which apply to every request it gets; other runs can share the server
        in_flight = re.findall(r"^vllm:num_requests_(?:running|waiting)\{.*\} (\S+)$", httpx.get(f"{cfg.base_url.removesuffix('/v1')}/metrics", timeout=10).text, re.M)
        assert in_flight, f"{cfg.name}: no vllm:num_requests_running or vllm:num_requests_waiting in the server's /metrics"
        assert sum(float(x) for x in in_flight) == 0, f"{cfg.name}: the server has requests in flight (running and waiting counts {in_flight}): its hooks apply to every request it gets, and this script sets and clears them"
    print(f"{gray}the server serves {served}{endc}")

rows = []
for i, (cfg, task) in enumerate(zip(cfgs, tasks)):
    print(f"{purple}=== {i + 1}/{len(cfgs)}: {cfg.name} ==={endc}")
    if cfg.ablate_vector is not None:   # the projection lives on the server (vllm-lens's /hooks); the other interventions ride in the requests or the served weights
        print(f"{gray}server hooks set for {cfg.name}: {set_hooks(cfg.base_url, cfg)}{endc}")
    start = time.time()
    try:
        [log] = eval(task, model=cfg.model, model_base_url=cfg.base_url, max_connections=cfg.max_connections, display=cfg.display, log_dir=str(ROOT / "logs" / cfg.env), log_model_api=True, model_args={"client_timeout": 3600}, score=cfg.score)
    finally:
        if cfg.ablate_vector is not None:
            print(f"{gray}server hooks cleared: {clear_hooks(cfg.base_url)}{endc}")
    assert log.status == "success", f"{log.location}: {log.status}, {log.error.message if log.error else 'no error recorded'}"
    if not cfg.score:
        print(f"{green}{len(log.samples)} unscored rollouts in {time.strftime('%H:%M:%S', time.gmtime(time.time() - start))}: ./score.py {Path(log.location).relative_to(ROOT)}{endc}")
        continue
    out, records = write_records(log, ROOT / "data" / "inspect")
    print(f"{green}{len(records)} rollouts in {time.strftime('%H:%M:%S', time.gmtime(time.time() - start))}, {sum(r['ids'] is not None for r in records)} with token ids: {out.relative_to(ROOT)}{endc}")
    run_rows = rate_rows(condition(cfg), records)
    show_table(HEADERS, run_rows)
    rows += run_rows
    if cfg.env == "grader" and cfg.prompts != "hack" and condition(cfg) != "none":
        show_table(SHIFT_HEADERS, shift_rows(condition(cfg), record_samples(records), base_samples(cfg)))
if len(cfgs) > 1:
    show_table(HEADERS, rows)
