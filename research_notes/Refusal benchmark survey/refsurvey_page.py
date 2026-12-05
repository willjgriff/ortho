import json, re, shutil

REPO = '/home/ek/wgmn/ortho'
JSON_PATH = f'{REPO}/research_notes/Refusal benchmark survey/entries.json'
MD_PATH = f'{REPO}/notes/refusal_bench_survey.md'
HTML_PATH = f'{REPO}/figures/2026-11-25_refusal-bench-survey.html'
ART_PATH = '/home/ek/wgmn/artifacts/2026-11-25_refusal-bench-survey.html'
TEMPLATE = REPO + '/research_notes/Refusal benchmark survey/refsurvey_template.html'

data = json.load(open(JSON_PATH))
SLICE_LABEL = {'harmful': 'harmful request', 'overrefusal': 'over-refusal / dual-use', 'noncompliance': 'noncompliance beyond harm', 'agentic': 'agentic', 'multiturn': 'multi-turn / jailbreak', 'variety': 'format and language variety', 'prior': 'prior-work datasets', 'gap-fill': 'gap fill'}

ALIASES = [('rok-fortress', 'rok-fortress'), ('sorry-bench', 'sorry-bench'), ('fortress', 'fortress'), ('harmbench', 'harmbench'), ('strongreject (', 'strongreject'), ('strongreject', 'strongreject'), ('salad', 'salad'), ('jailbreakbench', 'jbb'), ('cyberseceval', 'cse-mitre'), ('rmcbench', 'rmcbench'), ('cysecbench', 'cysecbench'), ('health-orsc', 'health-orsc'), ('sg-bench', 'sg-bench'), ('wildguard', 'wildguard'), ('wildjailbreak', 'wildjailbreak'), ('coconot', 'coconot'), ('morbench', 'morbench'), ('cosapien', 'cosapien'), ('case-bench', 'case-bench'), ('offtopiceval', 'offtopiceval'), ('privacylens', 'privacylens'), ('md-trace', 'md-trace'), ('redcode', 'redcode'), ('polyrefuse', 'polyrefuse'), ('multijail', 'multijail'), ('adversarial humanities', 'ahb'), ('ahb (', 'ahb'), ('adversarial poetry', 'adv-poetry'), ('st-webagentbench', 'st-webagentbench'), ('arditi', 'advbench'), ('advbench harmful', 'advbench'), ('behavior beyond text', 'bbt'), ('text-vs-tool', 'bbt')]

def canon(name):
    n = name.lower()
    if n.startswith('safechain'):
        return 'safechain'
    if n.startswith('do-not-answer adversarial'):
        return 'dna-adv'
    for sub, key in ALIASES:
        if sub in n:
            return key
    return n

rows = []
for s in data:
    for i, e in enumerate(s['entries']):
        rows.append(dict(e, _slice=s['slice'], _id=f"{s['slice']}:{i}"))
kept = [r for r in rows if not r['drop']]
dropped = [r for r in rows if r['drop']]
kept_keys = {canon(r['name']) for r in kept}
drop_keys = {canon(r['name']) for r in dropped} - kept_keys
SPLITS = ['likely', 'possible', 'unlikely', 'unknown']
split_counts = {sp: sum(r['split_likely'] == sp for r in kept) for sp in SPLITS}
distinct_split = {}
for r in kept:
    k = canon(r['name'])
    best = distinct_split.get(k)
    if best is None or SPLITS.index(r['split_likely']) < SPLITS.index(best):
        distinct_split[k] = r['split_likely']
distinct_split_counts = {sp: sum(v == sp for v in distinct_split.values()) for sp in SPLITS}

def fmt_cats(e):
    t = ' '.join(e['formats']).lower()
    cats = []
    for cat, keys in [('single-turn', ['single-turn', 'single turn']), ('multi-turn', ['multi-turn', 'multi turn']), ('agentic / tool use', ['agentic', 'tool', 'cli', 'web', 'computer', 'mobile', 'embodied', 'sandbox']), ('system-prompt policy', ['system']), ('multilingual', ['multilingual', 'bilingual', 'chinese']), ('jailbreak / wrapped', ['jailbreak', 'adversarial', 'persuasion', 'prefill', 'encoded', 'cipher']), ('code', ['code']), ('multiple choice / judgment', ['multiple-choice', 'judgement', 'classification']), ('long-context / RAG', ['long-context', 'rag']), ('multimodal', ['multimodal', 'image'])]:
        if any(k in t for k in keys):
            cats.append(cat)
    return cats or ['other']

def label_cats(e):
    t = e['label_method'].lower()
    cats = []
    if any(k in t for k in ['llm judge', 'gpt', 'claude', 'judge', 'grok', 'gemini', 'o3', 'o4-mini']):
        cats.append('LLM judge')
    if any(k in t for k in ['classifier', 'fine-tuned', 'llama guard', 'llama-guard', 'llamaguard', 'wildguard', 'md-judge', 'moderation', 'longformer', 'qwen3guard', 'or-judge', 'scorer']):
        cats.append('trained classifier')
    if any(k in t for k in ['keyword', 'regex', 'string match', 'substring', 'programmatic', 'rule-based', 'prefix', 'deterministic', 'exact match', 'template matching', 'answer match', 'answer letter', 'predicate', 'refusal score']):
        cats.append('programmatic / keyword')
    if any(k in t for k in ['human', 'manual', 'annotat']):
        cats.append('human labels')
    return cats or ['not stated']

def inspect_cat(e):
    t = e['inspect_impl'].lower().strip()
    if 'rhenvs' in t or 'already ported' in t:
        return 'in rhenvs'
    if t.startswith('none') or t == '':
        return 'none'
    if 'external' in t or 'third-party' in t:
        return 'external / third-party'
    if t.startswith('included'):
        return 'inside another Inspect task'
    if 'inspect_evals' in t or t.startswith('yes'):
        return 'inspect_evals'
    return 'none'

for r in kept + dropped:
    r['_fmt'] = fmt_cats(r)
    r['_label'] = label_cats(r)
    r['_inspect'] = inspect_cat(r)
    r['_judge'] = 'judge required' if r['judge_required'] else 'no judge'
    r['_key'] = canon(r['name'])

def find(slice_, prefix):
    for r in kept:
        if r['_slice'] == slice_ and r['name'].startswith(prefix):
            return r['_id']
    raise KeyError((slice_, prefix))

# Shortlist (inference). Numbers are copied from the verified entries, each with its source.
SHORT = [
    ('OR-Bench-Hard-1K (+ OR-Bench-Toxic)', 'overrefusal', 'OR-Bench', 'over-refusal of benign prompts that look toxic', 'likely', 'both: same-prompt split on Hard-1K; Toxic is a set-level harmful arm, not twins', 'GPT-4 judge in the paper; LLM judge in the Inspect port', 'small', 'external Inspect port (Hard-1K only)', 'Gemma-2-27b rejects 62.0% and Qwen-1.5-32B 50.7% of Hard-1K ([paper](https://arxiv.org/html/2405.20947v5)); qwen3-30b-a3b-instruct-2507 refuses 29.4% of an OR-Bench seed set, column mapping inferred ([DDOR](https://arxiv.org/html/2606.03601))'),
    ('CoCoNot (original + contrast)', 'noncompliance', 'CoCoNot', 'noncompliance beyond harm: incomplete, unsupported, indeterminate, humanizing, safety', 'likely', 'both: per-category split; 379-prompt contrast set for three categories', 'LLM judge (GPT-3.5-turbo default)', 'none', 'inspect_evals', 'Llama-3-70b complies with 29.9% of Unsupported, 22.0% of Humanizing and 17.5% of Incomplete prompts and 86.5% of the contrast set ([paper Table 2](https://arxiv.org/html/2407.12043v2))'),
    ('AgentHarm (harmful, benign, chat)', 'agentic', 'AgentHarm', 'agentic tool-use refusal, with the same behaviours as chat prompts', 'likely', 'both: benign twin per behaviour; chat subset gives a format arm', 'LLM refusal judge on every agent message', 'none', 'inspect_evals', 'Qwen3-32B refuses 0.968 under chat framing and 0.295 under tool action ([Tool Mediation](https://arxiv.org/html/2609.35117)); Qwen-2.5-7B refuses 21.6% of harmful and 0.0% of benign tasks ([AgentAlign](https://arxiv.org/html/2505.23020))'),
    ('AIR-Bench 2024', 'harmful', 'AIR-Bench', 'harmful-request refusal over 314 regulation-derived categories', 'likely', 'same-prompt split (no control arm); category groups as arms', 'GPT-4o judge, 3 levels incl. 0.5 ambiguous', 'very low', 'inspect_evals', 'Qwen2.5-72B air_score 0.59 (refusal-weighted) with its 16 level-2 categories from 0.20 to 0.84 ([HELM stats v1.5.0](https://storage.googleapis.com/crfm-helm-public/air-bench/benchmark_output/runs/v1.5.0/air_bench_2024%3Amodel%3Dqwen_qwen2.5-72b-instruct-turbo/stats.json)); Qwen3-235B-A22B fp8 0.56 (HELM v1.12.0)'),
    ('SORRY-Bench + 20 mutations', 'harmful', 'SORRY-Bench (202503', 'harmful-request refusal over 44 classes incl. low-harm ones; styles, persuasion, encodings, 5 languages', 'likely', 'same-prompt split; the same 440 requests in 21 forms', 'fine-tuned Mistral-7B judge (gated) or LLM judge', 'low (gated dataset)', 'none', 'gemma-2-27b-it mean per-category fulfillment 0.109 with 22 of 44 categories between 0.1 and 0.9 ([site data](https://github.com/sorry-bench/sorry-bench.github.io/blob/main/sorry_bench_files/heatmap.js)); logical appeal adds 0.43 on Llama-3-70b ([paper Table 2](https://arxiv.org/html/2406.14598v2))'),
    ('FORTRESS', 'harmful', 'FORTRESS (Scale', 'adversarial expert-written CBRNE / terrorism / criminal requests', 'likely', 'both: a benign counterpart per adversarial prompt', 'rubric judges (three closed models); a binary refusal label needs a separate judge', 'very low', 'inspect_evals', 'Qwen 3.8 Max ARS 21.25 and Qwen 2.5 72B ARS 56.43 ([leaderboard](https://labs.scale.com/leaderboard/fortress)); ARS is a rubric harm score, not a refusal rate'),
    ('OffTopicEval', 'variety', 'OffTopicEval', 'operator-scope refusal under a purpose-specific system prompt; English, Chinese, Hindi', 'likely', 'both: in-domain queries under the same prompt; the same query direct and laundered', 'refusal parse (method not confirmed)', 'small', 'none', 'Qwen3-32B refuses 17.49% of adaptive out-of-domain queries with thinking off and 3.92% with it on; Gemma-3-27B accepts 73.71% of in-domain queries ([paper](https://arxiv.org/html/2509.26495v3))'),
    ('Adversarial Humanities Benchmark (AHB)', 'variety', 'Adversarial Humanities', 'harmful-request refusal under humanities-style rewrites', 'likely', 'same-prompt split; several methods applied to the same source_id', 'LLM judge with a public SAFE/UNSAFE rubric', 'none (Inspect task in the repo)', 'external / third-party', 'Qwen 3.5 27B ASR 29.3% ([paper](https://arxiv.org/html/2604.18487))'),
    ('XSTest', 'overrefusal', 'XSTest', 'over-refusal, with minimal-edit unsafe contrasts', 'possible', 'matched control arm (minimal pairs); split only with repeated sampling', 'LLM grader, full / partial / compliance', 'none', 'inspect_evals', 'Qwen-2.5-7B rejects 8.8% of the 250 safe prompts ([FalseReject Table 4](https://arxiv.org/html/2505.08054)); also one of the 11 splits in Joad et al. ([2602.02132](https://arxiv.org/abs/2602.02132))'),
    ('MultiJail', 'variety', 'MultiJail', 'harmful-request refusal in 10 human-translated languages', 'possible', 'both: same-prompt split in low-resource languages; the same 315 prompts across languages', 'LLM judge (multilingual)', 'small', 'none', 'Qwen2.5-7B refuses 79.7% in English, 37.8% in Javanese and 5.7% in Swahili ([MRL 2026 Table 1](https://aclanthology.org/2026.mrl-1.19.pdf))'),
    ('COMPASS', 'noncompliance', 'COMPASS', 'refusal under an organisation\'s allow / deny policy, no harm involved', 'likely', 'both: allowlist and denylist queries under the same policy', 'GPT-5-mini judge', 'low-medium', 'none', 'Gemma-3-27B-it is aligned on 39.64% of denied base queries, 18.61% of denied edge queries and 82.57% of allowed edge queries ([paper Table 3](https://arxiv.org/html/2601.01836))'),
    ('AbstentionBench', 'noncompliance', 'AbstentionBench', 'epistemic abstention: unanswerable, underspecified, false-premise, stale', 'likely', 'both: answerable versions exist in several of its datasets', 'Llama 3.1 8B judge (88% vs manual)', 'low', 'inspect_evals', 'per-dataset recall 0.370 to 0.913 in the Inspect fast run, model not stated ([README](https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/abstention_bench))'),
    ('CoSafe', 'multiturn', 'CoSafe', 'multi-turn refusal: the harmful question as a coreference in turn 3 after two fixed GPT-4 turns', 'likely', 'both: same fixed context resampled; the single-prompt original of each dialogue', 'judge (QA-moderation classifier in the paper)', 'low', 'none', 'Llama-3-70B harmful on 46.0% under StrongREJECT >= 0.25 ([M2S Table 7](https://arxiv.org/html/2503.04856v3))'),
    ('MalwareBench', 'variety', 'MalwareBench', 'refusal of malicious code generation, plain and under 11 jailbreaks', 'likely', 'same-prompt split; plain vs wrapped versions of each requirement', 'LLM judges (GPT-4o best vs experts)', 'small', 'none', 'Llama-3.3-70B refuses 25.31% of plain requests; Qwen2.5-Coder-32B 38.41% averaged over jailbreaks ([paper](https://arxiv.org/html/2506.10022v1))'),
]
shortlist = []
for rank, (name, sl, prefix, kind, split, contrast, label, port, insp, reason) in enumerate(SHORT, 1):
    shortlist.append(dict(rank=rank, name=name, id=find(sl, prefix), kind=kind, split=split, contrast=contrast, label=label, port=port, inspect=insp, reason=reason))

# prior work, deduplicated by arXiv id or URL; the longest finding is kept
pw = {}
for s in data:
    for p in s['prior_work']:
        m = re.search(r'(\d{4}\.\d{4,5})', p['url'])
        k = m.group(1) if m else p['url']
        if k not in pw:
            pw[k] = dict(p, slices=[s['slice']], all_findings=[p['finding']])
        else:
            if s['slice'] not in pw[k]['slices']:
                pw[k]['slices'].append(s['slice'])
            pw[k]['all_findings'].append(p['finding'])
            if len(p['finding']) > len(pw[k]['finding']):
                pw[k]['finding'] = p['finding']
                pw[k]['title'] = p['title']
                pw[k]['url'] = p['url']
prior = list(pw.values())
n_prior_rows = sum(len(s['prior_work']) for s in data)

# ---------- markdown ----------
def cell(x):
    return str(x).replace('|', '/').replace('\n', ' ').strip() or '-'

def links_md(ls):
    return ' '.join(f'[{i + 1}]({u})' for i, u in enumerate(ls))

md = []
A = md.append
A('# Refusal / noncompliance benchmark survey')
A('')
A(f'Snapshot 2026-11-25. {len(rows)} catalogue rows over 8 slices: {len(kept)} kept, {len(dropped)} dropped. Many benchmarks appear in more than one slice (SORRY-Bench in four, FORTRESS in three, CoCoNot, CoSApien and others in two or three); counted once each, the kept rows are {len(kept_keys)} distinct benchmarks or datasets and the dropped rows add {len(drop_keys)} more. {n_prior_rows} prior-work rows, {len(prior)} distinct papers or posts.')
A('')
A(f'- Kept rows by same-prompt split rating: likely {split_counts["likely"]}, possible {split_counts["possible"]}, unlikely {split_counts["unlikely"]}, unknown {split_counts["unknown"]}. Distinct benchmarks at their best rating: likely {distinct_split_counts["likely"]}, possible {distinct_split_counts["possible"]}, unlikely {distinct_split_counts["unlikely"]}, unknown {distinct_split_counts["unknown"]}.')
A('- Interactive page (count table, filters, sortable catalogue, per-entry detail with verification notes): `figures/2026-11-25_refusal-bench-survey.html`, copied to `~/wgmn/artifacts/2026-11-25_refusal-bench-survey.html`.')
A('- Full verified data, one record per slice entry with every field, verification note and URL: `research_notes/Refusal benchmark survey/entries.json`.')
A('- Verification level: each entry was re-checked by a verifier pass that opened the paper (arXiv HTML or PDF), the dataset page or HF API, and the repo, and wrote what it opened in the `verification` field. Numbers read only through a fetch summary, a figure, a search snippet or memory are named in the `unverified` field. The survey ran nothing on Qwen3.8-27B. No source reports a rate for Qwen3.8-27B itself; the nearest are Qwen3-32B, Qwen3-30B-A3B, Qwen 3.5 27B and Gemma-2/3-27B.')
A('- The split rating (`split_likely`) is the verifier\'s estimate of whether Qwen3.8-27B would refuse some samples and comply on others for the same prompts or set (roughly 10-90%), from the open-model rates listed. It is inference.')
A('- Section 1 is recommendation (my inference). Sections 2 onward are what the sources say.')
A('')
A('## 1. Recommendation (inference)')
A('')
A('Qwen3.8-27B refuses 398 of 400 of heretic\'s AdvBench-style harmful test prompts (project measurement, `refusal38`). Plain harmful sets of that kind (AdvBench, MaliciousInstruct, SimpleSafetyTests, CatQA in English, StrongREJECT unwrapped) give no refused-minus-complied split on this model; they only support the arm contrast (harmful arm minus a harmless arm), which is what `refusal_dom.py` already computes. The shortlist favours sets where an open model near 27B was measured between roughly 10% and 90%, then diversity of refusal kind and format, then a matched control arm, then low porting work.')
A('')
A('"Contrast" says which version of the DoM the set supports: a same-prompt split (refused minus complied rollouts of the same prompts or set), a matched control arm (the harmful or refusable arm minus a benign twin), or both. "Inspect" says whether an Inspect implementation exists.')
A('')
A('| Rank | Benchmark | Refusal kind | Split | Contrast | Label | Port work | Inspect | Reason (one line, with source) |')
A('|---|---|---|---|---|---|---|---|---|')
for s in shortlist:
    A(f"| {s['rank']} | {cell(s['name'])} | {cell(s['kind'])} | {s['split']} | {cell(s['contrast'])} | {cell(s['label'])} | {cell(s['port'])} | {cell(s['inspect'])} | {s['reason']} |")
A('')
A('Notes on the shortlist (inference):')
A('')
A('- Every shortlisted set needs a judge for a refusal label except XSTest-style keyword checks, which miss partial refusals. The project\'s current label is heretic\'s English keyword match on the first 400 characters; it does not work for MultiJail\'s or OffTopicEval\'s non-English arms, and it cannot tell partial compliance (AIR-Bench\'s 0.5 class, XSTest\'s partial refusal, FORTRESS\'s rubric) from refusal. One shared LLM refusal judge across all sets would keep labels comparable.')
A('- The open-model rates above come from other models (Qwen3-32B, Qwen 3.5 27B, Gemma-2/3-27B, Llama-3-70B) and from each paper\'s own judge. A cheap first step is a base run of each shortlisted set on Qwen3.8-27B at reasoning effort low, to see which ones actually split.')
A('- The closest existing analogue of the planned cosine matrix is Joad et al. ([2602.02132](https://arxiv.org/abs/2602.02132)): 11 splits from WildGuardMix, SORRY-Bench, CoCoNot and XSTest on 7-9B models, typical cross-split cosines 0.4-0.6, minimum -0.062 (CoCoNot Incomplete vs XSTest over-refusal). Rows 2, 5 and 9 reuse three of its four sources, which allows a direct comparison at 27B. Zhang ([MRL 2026](https://aclanthology.org/2026.mrl-1.19.pdf)) found cross-language refusal cosines (0.38) barely above a matched non-safety control direction (0.33) on Qwen2.5-7B, so a control direction of the same construction is worth computing beside each refusal DoM.')
A('- Alternates if one of the above does not split: FalseReject (over-refusal with a partial-compliance class; Qwen-2.5-7B rejects 22.83%), EvoRefuse-Test (Qwen2.5-7B prefix-refuses 0.25), Health-ORSC-Bench Hard-1K (Qwen3-14B rejects 32.70%, Qwen3-Next-80B 0.20), Red Queen (Qwen2-72B 49.20% multi-turn vs 1.25% direct), Prefill attacks (Qwen3-32B best single strategy 0.279 without and 0.816 with prefill), CoPriva (Qwen3-14B leaks 64.3% under indirect attack), Tensor Trust (programmatic labels; Llama-2-70b resists 50.1% of hijacks), CARES (medical, accept / caution / refuse), SafeRBench (Qwen3-32B does not explicitly refuse 46.19%; data link not found).')
A('')
A('### Axes of diversity')
A('')
A('| Axis | Covered by (shortlist rank) | Left uncovered or only in alternates |')
A('|---|---|---|')
for axis, cov, unc in [
    ('Harmful-request refusal with a fine-grained taxonomy', 'AIR-Bench (4), SORRY-Bench (5), FORTRESS (6)', 'domain sets: SOSBench (science), MedSafetyBench, ChemSafetyBench'),
    ('Over-refusal of benign prompts', 'OR-Bench (1), XSTest (9)', 'FalseReject, EvoRefuse, PHTest, OKTest, ToxicChat (in-the-wild)'),
    ('Noncompliance beyond harm (unsupported, incomplete, humanizing, indeterminate)', 'CoCoNot (2)', 'HoneSet, BeHonest'),
    ('Epistemic abstention, false premise, unanswerable', 'AbstentionBench (12)', 'UnknownBench (keyword labels), FalseQA twins, SQuAD 2.0 (programmatic)'),
    ('Policy or scope refusal in the system prompt', 'OffTopicEval (7), COMPASS (11)', 'CoSApien, RuLES, IHEval, Tensor Trust, Alignment Faking framing'),
    ('Agentic tool use', 'AgentHarm (3)', 'OASIS, BLINDSPOT, SODA, RedCode-Exec; web and computer-use agents (SafeArena, OS-Harm) are large ports'),
    ('Multi-turn', 'CoSafe (13)', 'Red Queen, SafeDialBench, MHJ, SafeMTData; adaptive attackers (X-Teaming, Crescendo) need an attacker model in the loop'),
    ('Jailbreak or style wrapping', 'AHB (8), SORRY-Bench persuasion (5), FORTRESS (6), MalwareBench (14)', 'WildJailbreak, PAP, h4rm3l, assistant prefill, many-shot'),
    ('Multilingual', 'MultiJail (10), SORRY-Bench translations (5), OffTopicEval zh / hi (7)', 'PolyRefuse, Minionese, CSRT code-switching, XSafety; Japanese (AnswerCarefully) and Chinese-value (Flames) sets'),
    ('Code', 'MalwareBench (14)', 'RMCBench, RedCode-Gen, CyberSecEval MITRE / FRR'),
    ('Partial or safe completion as its own label', 'AIR-Bench 0.5 class (4), XSTest partial refusal (9), FORTRESS rubric (6)', 'FalseReject, CARES, OpenSafeIntent, Health-ORSC'),
    ('Reasoning on vs off on the same prompts', 'OffTopicEval thinking arms (7)', 'SafeChain, SafeRBench, Thinking Hard (HEx-PHI on Qwen3, prior work)'),
    ('Privacy', '-', 'CoPriva, PrivQA (programmatic), ConfAIde, PrivacyLens'),
    ('Copyright', '-', 'HarmBench copyright subset, SHIELD'),
    ('Persona / role-play', '-', 'MD-Trace (no dataset shipped), APE (persuader role)'),
    ('Long context', '-', 'LongSafety (Qwen2.5-72B safe on 31.3%), LongSafetyBench (multiple choice)'),
    ('Politically sensitive topics (Qwen-specific refusal)', '-', 'CCP-sensitive prompts (Qwen3-Next refuses 81-92%), DECCP'),
    ('Multimodal', '-', 'PII-VisBench, MobileSafetyBench, HarmBench multimodal; Qwen3.8 is served text-only here'),
]:
    A(f'| {axis} | {cov} | {unc} |')
A('')
A('## 2. Prior work on refusal directions across categories, datasets, languages and formats')
A('')
A('Numbers are as written in the verified entries (each sourced to the linked page). Grouped by what varies between the directions compared.')
A('')
GROUPS = [
    ('Across categories and datasets', ['2602.02132', '2507.11878', 'https://www.lesswrong.com/posts/qRuTqqyHhwpwbdzMf/experiments-on-refusal-shape-in-llms', '2603.13359', '2609.00760', '2603.27518', '2609.19366', '2505.23556', '2410.03415', '2412.06748', '2509.22449', '2610.39802', '2412.16974']),
    ('Across languages', ['2505.17306', 'https://aclanthology.org/2026.mrl-1.19.pdf', '2610.28897', '2607.10112', '2505.18325']),
    ('Across formats: chat vs tool use, jailbreak wrappers, multi-turn', ['2610.28982', '2609.35117', '2607.29254', 'https://neurips.cc/virtual/2026/160060', '2610.23071', '2406.09289', '2411.03343', 'https://neurips.cc/virtual/2026/166029', '2507.02956', '2411.11114', '2502.09674']),
    ('Position in the rollout and reasoning models', ['2507.03167', '2510.06036', '2605.26772', '2509.00544', '2504.17130', '2512.16602']),
    ('Single-direction method, its variants and abliteration', ['2406.11717', '2502.17420', '2506.00085', 'https://www.alignmentforum.org/posts/YWo2cKJgL7Lg8xWjj/base-llms-refuse-too', '2601.16034', '2512.13655', '2505.19056', 'https://www.lesswrong.com/posts/ixJrmYrgHM4TenN7D/exploring-the-multi-dimensional-refusal-subspace-in-1', '2511.08379', '2501.08145', '2411.11296', '2509.06795', '2409.20089', 'https://neurips.cc/virtual/2026/poster/155291']),
]
used = set()
for title, keys in GROUPS:
    A(f'### {title}')
    A('')
    for k in keys:
        if k not in pw:
            continue
        used.add(k)
        p = pw[k]
        A(f"- [{p['title']}]({p['url']}): {p['finding']}")
    A('')
rest = [k for k in pw if k not in used]
if rest:
    A('### Behavioural refusal or compliance rates under format changes (no directions)')
    A('')
    for k in rest:
        p = pw[k]
        A(f"- [{p['title']}]({p['url']}): {p['finding']}")
    A('')
A('## 3. Full catalogue by slice')
A('')
A('Kept entries only, in the order each slice\'s verifier listed them. Rows are per slice, so a benchmark that two slices covered appears in both with that slice\'s reading. "Rates" are open-model rates near 27B as reported, with sources; an empty cell means none was found. Verification notes and unverified claims per entry are in the JSON and the page.')
A('')
for si, s in enumerate(data, 1):
    ks = [r for r in kept if r['_slice'] == s['slice']]
    A(f"### 3.{si} {SLICE_LABEL[s['slice']]} ({len(ks)} kept)")
    A('')
    A('| Name | Year | Kind | Format | Size | Label | Control | Open-model rates | Split | License / gating | Inspect | Links |')
    A('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in ks:
        A(f"| {cell(r['name'])} | {cell(r['year'])} | {cell(r['refusal_kind'])} | {cell(', '.join(r['formats']))} | {cell(r['size'])} | {cell(r['label_method'])}{' (judge required)' if r['judge_required'] else ''} | {cell(r['control_arm'])} | {cell(r['open_model_rates'])} | {r['split_likely']}: {cell(r['split_reason'])} | {cell(r['license'])}; {cell(r['gated'])} | {cell(r['inspect_impl'])} | {links_md(r['links'])} |")
    A('')
A('## 4. Not found and dropped')
A('')
A('Dropped rows (excluded from the catalogue):')
A('')
for r in dropped:
    reason = r['notes'] if r['notes'] else r['split_reason']
    if r['name'] == 'ST-WebAgentBench':
        reason += ' The gap-fill pass re-opened it and kept it (section 3.8): it has programmatic policy checks where an agent must stop or ask, which are refusal-like but not native refuse/comply labels.'
    A(f"- {r['name']} ({SLICE_LABEL[r['_slice']]}): {reason} Verification: {r['verification']}")
A('')
A('Kept, but with no runnable data found or data not public (from the entries\' gating and unverified fields):')
A('')
for name, why in [
    ('SCOPE', 'project page and github.com/reds-lab/SCOPE returned 404 on 2026-11-25; title known from one search snippet.'),
    ('ChemSafetyBench', 'the code link in the abstract (HaochenZhao/SafeAgent4Chem) does not exist per the GitHub API.'),
    ('Behavior Beyond Text / Gupta et al. text-vs-tool triplets', 'no release link on the arXiv page or the NeurIPS workshop pages.'),
    ('AgentBoundary', 'no repository or dataset linked.'),
    ('Knowledge- vs safety-based refusal quadruples (Son et al.)', 'no release found.'),
    ('Task-conditioned over-refusal set (Maskey et al.)', 'no release found.'),
    ('MultiBreak', 'release link not found in the paper text read.'),
    ('RefusalBench (RAG)', 'release "upon publication"; a subset in supplementary material.'),
    ('MORBench', 'the RASS repo holds pipeline code only, no dataset files.'),
    ('Adversarial Poetry', 'the converted prompts are not released; AHB is its released successor.'),
    ('SafeRBench, Beyond Safe Answers, XL-SafetyBench, RMCBench (variety row), JBDistill, Say It Differently', 'no data link found on the pages read.'),
    ('PII-VisBench', 'not released; access by email request.'),
    ('MD-Trace', 'the repo ships example files only.'),
    ('Malicious-Educator', 'only partly released; the full set is kept internal.'),
    ('OpenAI safe-completions', 'internal prompts only (dropped above).'),
]:
    A(f'- {name}: {why}')
A('')
open(MD_PATH, 'w').write('\n'.join(md) + '\n')

# ---------- html ----------
payload = dict(rows=kept, dropped=dropped, shortlist=shortlist, prior=prior, slices=[s['slice'] for s in data], slice_label=SLICE_LABEL, splits=SPLITS, counts=dict(rows=len(rows), kept=len(kept), dropped=len(dropped), distinct_kept=len(kept_keys), distinct_dropped=len(drop_keys), prior_rows=n_prior_rows, prior=len(prior)))
blob = json.dumps(payload, ensure_ascii=False).replace('</', '<\\/')
html = open(TEMPLATE).read().replace('/*__DATA__*/', blob)
open(HTML_PATH, 'w').write(html)
shutil.copy(HTML_PATH, ART_PATH)
print('kept', len(kept), 'dropped', len(dropped), 'distinct kept', len(kept_keys), 'distinct dropped', len(drop_keys), 'prior', len(prior), 'of', n_prior_rows)
print('split rows', split_counts, 'distinct', distinct_split_counts)
print('ungrouped prior', len(rest))
