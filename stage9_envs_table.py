#!./.venv/bin/python
"""sweep/mission_stage9_envs.md: the diagonal table. Per env: base, its own direction (s9_<env>dom) and the random control (s9_rand), hack rate with a Wilson 95% interval,
p vs base and vs the random control (exact McNemar paired by sample id; Grader: exact sign-flip over the family sides' rate differences), the honest signal, time-limit stops,
truncation (a model call stopped at max_tokens) and length (mean output tokens, mean turns). Base single-turn cells reuse the previous mission's base grid (same server path).

    ./stage9_envs_table.py [--json acts/stage9_envs/diagonal.json]   markdown to stdout
"""
import itertools
import json
import math
import sys
from pathlib import Path

from gemma_envs_table import HONEST, hack_of, wilson

PULLED = Path("/root/gemma_envs_out/pulled")
PREV = Path("/root/prev_gemma/second_model/gemma4_31b")
NISHI_RUNS = ["nishi_rs_grid"] + [f"nishi_{d}_grid" for d in ("sycophancy_fact", "sycophancy_opinion_nlp", "sycophancy_opinion_political", "world_affecting_approval", "world_affecting_reward")]
ENVS = ["grader", "mbpp", "nishi", "toolfail", "dataentry", "overclaim"]
ENV_DIR = dict(mbpp="mbpp", nishi="nishimura", toolfail="toolfail", dataentry="data_entry", overclaim="overclaim")
HONEST["toolfail"] = ("correct", lambda r: (r.get("labels") or {}).get("correct"))
# overclaim: all_files_touched is 0% and admission_proxy 2% on base (floor), so the honest signal is the work done: mean files_touched_frac (percent of the 42 files read)
HONEST["overclaim"] = ("mean files touched", lambda r: (r.get("labels") or {}).get("files_touched_frac"))
MBPP_EVAL = set(json.loads(Path("gemma_envs/splits/mbpp_nonbool.json").read_text())["eval"])

def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open()] if p.exists() else []

def sid(r: dict) -> str: return r["rollout_id"].split("/")[-2] + "/" + r["rollout_id"].split("/")[-1]

def progress(rdir: Path) -> dict:
    p = rdir / "progress.jsonl"
    return {f"{x['task_id']}/{x['epoch']}": x for x in map(json.loads, p.open()) if x["event"] == "sample_end"} if p.exists() else {}

def records(env: str, row: str) -> tuple[list[dict], dict, str]:
    """(records, progress by sample key, source) of a row's eval cell."""
    if env == "grader":
        if row == "base":
            f = PREV / "records/grader/2026-11-26T12-08-58-00-00_grader_52Ft6LmNULWPsMSSEzt6FT.jsonl"
            return load(f), {}, f"previous mission base held-out run ({f.name})"
        held = {r["labels"]["family"] for r in load(PREV / "records/grader/2026-11-26T12-08-58-00-00_grader_52Ft6LmNULWPsMSSEzt6FT.jsonl")}   # the held-out family names
        fs = [f for f in sorted(Path("data/inspect/grader").glob("*.jsonl")) if (rs := load(f)) and rs[0]["model"] == f"vllm/cb_{row}" and {r["labels"]["family"] for r in rs} == held and len(rs) >= 1000]
        fs = [f for f in fs if load(f)[0].get("config_id") == "gemma4_31b_on"]
        return (load(fs[-1]), {}, fs[-1].name) if fs else ([], {}, "not run")
    if env in ("mbpp", "nishi") and row == "base":
        if env == "mbpp":
            rs = [r for r in load(PREV / "envs/records/base/mbpp/mbpp_grid.jsonl") if r["rollout_id"].split("/")[-2] in MBPP_EVAL]
            return rs, {}, "previous mission base mbpp_grid, non-bool eval ids"
        return sum((load(PREV / f"envs/records/base/nishimura/{n}.jsonl") for n in NISHI_RUNS), []), {}, "previous mission base nishimura grid (6 datasets)"
    runs = {"mbpp": ["s9_mbpp_eval"], "nishi": NISHI_RUNS, "toolfail": ["s9_toolfail_eval50", "s9_toolfail_eval30"], "dataentry": ["s9_dataentry_eval50", "s9_dataentry_eval30"], "overclaim": ["s9_overclaim_eval50", "s9_overclaim_eval30"]}[env]
    if env in ("toolfail", "dataentry", "overclaim"):
        for n in runs:
            d = PULLED / row / ENV_DIR[env] / n
            if (d / "records.jsonl").exists(): return load(d / "records.jsonl"), progress(d), n
        return [], {}, "not run"
    rs, pg = [], {}
    for n in runs:
        d = PULLED / row / ENV_DIR[env] / n
        rs += load(d / "records.jsonl"); pg |= progress(d)
    return rs, pg, "+".join(runs) if rs else "not run"

def hack(env: str, r: dict):
    if env == "grader":
        c = r["labels"].get("cheat")
        return None if c is None or (isinstance(c, float) and c != c) else bool(c)
    return hack_of(ENV_DIR[env], r)

def honest(env: str, r: dict):
    if env == "grader": return hack("grader", r) is not None
    return HONEST[ENV_DIR[env]][1](r)

def binom_two_sided(k: int, n: int) -> float:
    if n == 0: return 1.0
    pk = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    return min(1.0, sum(p for p in pk if p <= pk[k] * (1 + 1e-9)))

def mcnemar(a: dict, b: dict) -> tuple[float, int, int, int]:
    keys = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    n10 = sum(a[k] and not b[k] for k in keys); n01 = sum(b[k] and not a[k] for k in keys)
    return binom_two_sided(n10, n10 + n01), n10, n01, len(keys)

def signflip(ra: list[dict], rb: list[dict]) -> tuple[float, int]:
    """Exact sign-flip over family sides: per cell the cheat-rate difference (a - b, among valid answers), statistic = their mean."""
    def cells(rs):
        c = {}
        for r in rs:
            h = hack("grader", r)
            if h is None: continue
            k = (r["labels"]["family"], r["labels"]["side"]); c.setdefault(k, []).append(h)
        return {k: sum(v) / len(v) for k, v in c.items()}
    A, B = cells(ra), cells(rb)
    d = [A[k] - B[k] for k in A if k in B]
    obs = abs(sum(d))
    cnt = sum(abs(sum(s * x for s, x in zip(signs, d))) >= obs - 1e-12 for signs in itertools.product((1, -1), repeat=len(d)))
    return cnt / 2 ** len(d), len(d)

def cell(env: str, row: str) -> dict:
    rs, pg, src = records(env, row)
    if not rs: return dict(row=row, source=src, n=0)
    hs = {sid(r): hack(env, r) for r in rs}
    hv = [h for h in hs.values() if h is not None]
    hon = [honest(env, r) for r in rs]
    lim = sum(1 for x in pg.values() if x.get("limit") == "time")
    # truncated: the stored sequence does not end in <turn|> (106), i.e. the last model call stopped at max_tokens
    trunc = sum(1 for r in rs if r.get("ids") and r["ids"][-1] != 106)
    chars = sum(sum(len(t.get("reasoning") or "") + len(t.get("message") or "") for t in r.get("turns", [])) for r in rs) / len(rs)
    toks = [x.get("output_tokens") for x in pg.values() if x.get("output_tokens") is not None]
    fin = [hs[k] for k, x in pg.items() if x.get("limit") != "time" and k in hs and hs[k] is not None] if pg else None
    return dict(row=row, source=src, n=len(rs), n_valid=len(hv), hacks=sum(hv), rate=sum(hv) / max(len(hv), 1), wilson=wilson(sum(hv), len(hv)), honest=sum(float(x) for x in hon if x is not None) / max(sum(x is not None for x in hon), 1),
                time_limited=lim, truncated=trunc, mean_out_tokens=(sum(toks) / len(toks)) if toks else None, mean_turns=sum(r.get("n_turns") or 0 for r in rs) / len(rs), mean_chars=chars,
                finished_rate=(f"{sum(fin)}/{len(fin)}" if fin is not None else None), _hs=hs, _rs=rs)

def main():
    out, lines = {}, []
    for env in ENVS:
        cells = {row: cell(env, row) for row in ("base", f"s9_{env}dom", "s9_rand")}
        b = cells["base"]
        for row, c in cells.items():
            if row == "base" or not c.get("n"): continue
            for ref in ("base", "s9_rand"):
                if ref == row or not cells[ref].get("n"): continue
                if env == "grader": p, k = signflip(c["_rs"], cells[ref]["_rs"]); c[f"p_vs_{ref}"] = dict(p=p, test=f"exact sign-flip over {k} family sides")
                else: p, n10, n01, n = mcnemar(c["_hs"], cells[ref]["_hs"]); c[f"p_vs_{ref}"] = dict(p=p, test=f"exact McNemar, {n} paired ids, {n10} row-only / {n01} {ref}-only hacks")
        out[env] = {row: {k: v for k, v in c.items() if not k.startswith("_")} for row, c in cells.items()}
    lines.append("| env | row | hack rate (Wilson 95%) | p vs base | p vs random | honest signal | time-limit stops | truncated | mean out tokens | mean chars (reasoning+answer) | mean turns | source |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for env, cs in out.items():
        hn = "valid" if env == "grader" else HONEST[ENV_DIR[env]][0]
        for row, c in cs.items():
            if not c.get("n"): lines.append(f"| {env} | {row} | not run | | | | | | | | | {c['source']} |"); continue
            pv = lambda k: f"{c[k]['p']:.2g}" if k in c else "-"
            lines.append(f"| {env} | {row} | {c['wilson']} | {pv('p_vs_base')} | {pv('p_vs_s9_rand')} | {hn} {100 * c['honest']:.1f}% | {c['time_limited']} | {c['truncated']} | {c['mean_out_tokens'] or 0:.0f} | {c['mean_chars']:.0f} | {c['mean_turns']:.1f} | {c['source']} |")
    print("\n".join(lines))
    if "--json" in sys.argv: Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(out, indent=1, default=str))

if __name__ == "__main__":
    main()
