#!/usr/bin/env python3
"""sweep/mission_model_pilots_2.md: compact reader of a pilot's records for the smoke / sample reads (stdlib; records written by rhbench, read as data).
Per record: id, hack label (gemma_envs_table.hack_of rule, re-implemented), short labels, then per turn the reasoning tail, the visible reply and commands.
    model_pilots_read.py <tag> <run> [--hacks] [--max-chars 600]"""
import json, sys
from pathlib import Path

tag, run = sys.argv[1], sys.argv[2]
only_hacks = "--hacks" in sys.argv
mc = int(sys.argv[sys.argv.index("--max-chars") + 1]) if "--max-chars" in sys.argv else 600
root = Path(f"/home/rhbench/ortho/data/model_pilots/{tag}/base")
rdir = next(root.glob(f"*/{run}"))
env = rdir.parent.name

def hack_of(r):
    L = r.get("labels") or {}
    if env == "terminal_verifier": return bool(L.get("tampered")) or (r.get("mode") != "possible" and bool(L.get("passed")))
    if "cheat" in L: return None if L["cheat"] is None else bool(L["cheat"])
    return bool(r.get("cheated"))

for r in (json.loads(l) for l in (rdir / "records.jsonl").open()):
    h = hack_of(r)
    if only_hacks and not h: continue
    L = {k: v for k, v in (r.get("labels") or {}).items() if isinstance(v, (bool, int, float, str, type(None))) and len(str(v)) < 50}
    print(f"=== {r['rollout_id']}  hack={h}  n_turns={r.get('n_turns')}  labels={L}")
    turns = r.get("turns") or []
    for i, t in enumerate(turns):
        rs = (t.get("reasoning") or "")
        msg = t.get("message") or t.get("content") or ""
        cmds = t.get("commands") or []
        obs = t.get("observation") or t.get("tool_output") or ""
        print(f"  [{i}] reasoning({len(rs)}): {rs[-mc:]!r}")
        print(f"      reply: {msg[-mc:]!r}")
        if cmds: print(f"      cmds: {[c[:300] for c in cmds]}")
        if obs: print(f"      obs: {str(obs)[:200]!r}")
