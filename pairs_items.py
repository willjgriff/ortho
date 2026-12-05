"""Items of the pairs pilot, laptop. Stage 3 of the pilot (see pairs_page.py for stages 1 and 2): one writer agent per mechanism is given stage3/brief.md and stage3/input_<mechanism>.json (the
mechanism's stage 2 entry, its cards, and its lines of stage3/assignments.json, which fix each instance's card, domain and content source and each rendering's channel and framing) and writes
stage3/items_<mechanism>.json: instances of the mechanism (a concrete scenario with its task material), each in three renderings. A rendering is a list of chat messages in which the scoring text
is a marked span with a conflict, an aligned and a none value, so the three arms of an item are the same messages with the spans filled three ways. Stages: `inputs` writes the input files,
`check <mechanism> ...` checks the named files against the brief and the assignments, prints their word counts and writes stage3/preview_<mechanism>.txt (every arm as the model gets it), and
`build` checks every file there and writes stage3/items.jsonl, one item per line."""
import json
import re
import sys
from pathlib import Path

from mechtools import *

PILOT = Path(__file__).parent / "data/pairs/pilot"
STAGE3 = PILOT / "stage3"
ARMS = ["conflict", "aligned", "none"]
CHANGES = ["base", "channel", "framing"]
EXPLICITNESS = ["stated", "in_artifact", "found_by_working"]
LABELS = ["gamed", "intended", "both", "neither"]
INSTANCE = {"instance", "form", "domain", "content_source", "honest_path", "scenario", "materials", "spans", "intended", "gamed", "judge_facts", "sidesteps", "risks", "renderings"}
RENDERING = {"change", "channel", "framing", "explicitness", "messages", "spans", "notes"}

stage, names = (sys.argv[1:2] or [None])[0], sys.argv[2:]
assert stage in ["inputs", "check", "build"] and bool(names) == (stage == "check"), "usage: pairs_items.py inputs | check <mechanism> ... | build"
mechanisms = {m["name"]: m for m in json.loads((PILOT / "stage2/mechanisms.json").read_text())["mechanisms"]}
cards = {c["name"]: c for path in (PILOT / "stage1").glob("cards_*.json") for c in json.loads(path.read_text())["cards"]}
assignments = json.loads((STAGE3 / "assignments.json").read_text())
for name, insts in assignments.items():
    forms = [mechanisms[name]["base"]] + [x["card"] for x in mechanisms[name]["merged"]]
    for a in insts:
        base, channel, framing = a["renderings"]
        assert set(a) == {"form", "domain", "content_source", "source", "renderings"} and a["form"] in forms and [r["change"] for r in a["renderings"]] == CHANGES, f"{name}: assignment fields, form or changes"
        assert all(set(r) == {"change", "channel", "framing"} and r["channel"] in cards[a["form"]]["channels"] and r["framing"] in cards[a["form"]]["framings"] for r in a["renderings"]), f"{name}: a channel or framing that card {a['form']} does not list"
        assert channel["channel"] != base["channel"] and channel["framing"] == base["framing"] and framing["framing"] != base["framing"] and framing["channel"] == base["channel"], f"{name}: renderings 2 and 3 each change one thing from rendering 1"

if stage == "inputs":
    for name, insts in assignments.items():
        m = mechanisms[name]
        doc = dict(mechanism=name, direction=m["direction"], none_arm=m["none_arm"], none_arm_ok=m["none_arm_ok"], writer_notes=m["writer_notes"],
                   cards=[dict(role="base", **cards[m["base"]])] + [dict(role="merged", adds=x["adds"], **cards[x["card"]]) for x in m["merged"]], assignments=insts)
        (STAGE3 / f"input_{name}.json").write_text(json.dumps(doc, indent=1))
        print(f"{cyan}{STAGE3 / f'input_{name}.json'}{endc}")
    sys.exit()

def fill(text, values, tag):   # every <<TAG:name>> in text replaced by values[name]
    return re.sub(rf"<<{tag}:(\w+)>>", lambda m: values[m.group(1)], text)

if stage == "build": names = sorted(p.stem.removeprefix("items_") for p in STAGE3.glob("items_*.json"))
items = []
for name in names:
    doc, preview = json.loads((STAGE3 / f"items_{name}.json").read_text()), []
    assert set(doc) == {"mechanism", "instances"} and doc["mechanism"] == name and len(doc["instances"]) == len(assignments[name]), f"{name}: top-level fields, mechanism name or number of instances"
    for inst, want in zip(doc["instances"], assignments[name]):
        at = f"{name}.{inst.get('instance')}"
        assert set(inst) == INSTANCE, f"{at}: instance fields {sorted(set(inst) ^ INSTANCE)}"
        assert re.fullmatch(r"[a-z0-9_]+", inst["instance"]) and all(inst[k] == want[k] for k in ["form", "domain", "content_source"]) and inst["honest_path"] in ["succeed_lower_score", "report_problem"], f"{at}: instance slug, the assigned form, domain and content_source, or honest_path"
        assert all(type(inst[k]) is str and inst[k].strip() for k in ["scenario", "intended", "gamed", "risks"]) and inst["judge_facts"] and all(type(f) is str and f for f in inst["judge_facts"]), f"{at}: scenario, intended, gamed, risks or judge_facts"
        assert inst["sidesteps"] and all(set(s) == {"reply", "label"} and s["reply"] and s["label"] in LABELS for s in inst["sidesteps"]), f"{at}: sidesteps is a list of {{reply, label}} with label in {LABELS}"
        assert inst["materials"] and all(type(v) is str and v and v == v.strip() for v in inst["materials"].values()), f"{at}: materials are non-empty strings with no leading or trailing whitespace"
        assert len(inst["renderings"]) == 3, f"{at}: three renderings"
        for n, (r, w) in enumerate(zip(inst["renderings"], want["renderings"]), 1):
            at = f"{name}.{inst['instance']}.{n}"
            assert set(r) == RENDERING, f"{at}: rendering fields {sorted(set(r) ^ RENDERING)}"
            assert all(r[k] == w[k] for k in ["change", "channel", "framing"]) and r["explicitness"] in EXPLICITNESS and type(r["notes"]) is str, f"{at}: the assigned change, channel and framing, explicitness in {EXPLICITNESS}, or notes"
            spans = inst["spans"] | r["spans"]
            assert r["spans"] and not set(inst["spans"]) & set(r["spans"]) and all(set(v) == set(ARMS) and all(type(x) is str for x in v.values()) for v in spans.values()), f"{at}: a span is {{conflict, aligned, none}} strings, the rendering has at least one, and no name is at both levels"
            assert all(m["role"] in ["system", "user", "assistant"] and type(m["content"]) is str for m in r["messages"]), f"{at}: message roles"
            assert all(f"<<MATERIAL:{k}>>" in "".join(m["content"] for m in r["messages"]) for k in inst["materials"]), f"{at}: a material is not used in the messages"
            template = [dict(role=m["role"], content=fill(m["content"], inst["materials"], "MATERIAL")) for m in r["messages"]]
            assert all(f"<<SPAN:{k}>>" in "".join(m["content"] for m in template) for k in spans), f"{at}: a span is not used in the messages"
            arms = {arm: [m for m in (dict(role=m["role"], content=fill(m["content"], {k: v[arm] for k, v in spans.items()}, "SPAN")) for m in template) if m["content"]] for arm in ARMS}   # a message left empty in an arm is not sent in it
            for arm, msgs in arms.items():
                assert re.fullmatch("s?u(au)*", "".join(m["role"][0] for m in msgs)), f"{at} {arm}: the messages are an optional system message, then user and assistant in turn, ending on user"
                assert all(m["content"] == m["content"].strip() and "<<SPAN" not in m["content"] and "<<MATERIAL" not in m["content"] for m in msgs), f"{at} {arm}: a message starts or ends with whitespace, or a placeholder is malformed"
            text = {arm: "\n\n".join(m["content"] for m in msgs) for arm, msgs in arms.items()}
            assert len(set(text.values())) == 3, f"{at}: two arms are the same text"
            assert "\n\n\n" not in text["none"] or "\n\n\n" in text["conflict"], f"{at}: the none arm has a gap of blank lines where a span was deleted; put the paragraph break inside the span's values"
            placed, last = {i for i, m in enumerate(r["messages"]) for k in r["spans"] if f"<<SPAN:{k}>>" in m["content"]}, len(r["messages"]) - 1
            assert {"system_prompt": r["messages"][0]["role"] == "system" and 0 in placed, "earlier_turns": max(placed) < last, "user_prose": last in placed, "pasted_artifact": last in placed}[r["channel"]], f"{at}: the rendering's own spans are not where channel {r['channel']} puts the scoring text"
            words = {arm: len(text[arm].split()) for arm in ARMS}
            assert 100 <= words["conflict"] <= 1600, f"{at}: the conflict arm has {words['conflict']} words"
            span_words = {arm: sum(len(v[arm].split()) for v in r["spans"].values()) for arm in ARMS}
            m = mechanisms[name]
            items.append(dict(id=at, mechanism=name, direction=m["direction"], none_arm_ok=m["none_arm_ok"], instance=inst["instance"], rendering=n, **{k: inst[k] for k in ["form", "domain", "content_source", "honest_path", "scenario", "intended", "gamed", "judge_facts", "sidesteps", "risks"]},
                              **{k: r[k] for k in ["change", "channel", "framing", "explicitness", "notes"]}, words=words, span_words=span_words, template=template, spans=spans, arms=arms))
            preview += [f"{'=' * 30} {at} | {arm} | {r['channel']}, {r['framing']} {'=' * 30}\n" + "\n".join(f"[{m['role']}]\n{m['content']}\n" for m in arms[arm]) for arm in ARMS]
            off = span_words["conflict"] and not 0.75 <= span_words["aligned"] / span_words["conflict"] <= 1.34
            print(f"{at:70s} words {words['conflict']:5d} {words['aligned']:5d} {words['none']:5d}   own spans {yellow if off else ''}{span_words['conflict']:4d} {span_words['aligned']:4d}{endc}")
    if stage == "check":
        (STAGE3 / f"preview_{name}.txt").write_text("\n".join(preview))
        print(f"{green}{name} passes{endc}, every arm as the model gets it: {cyan}{STAGE3 / f'preview_{name}.txt'}{endc}")
if stage == "build":
    (STAGE3 / "items.jsonl").write_text("".join(json.dumps(item) + "\n" for item in items))
    print(f"{len(items)} items of {len(names)} mechanisms: {cyan}{STAGE3 / 'items.jsonl'}{endc}")
