"""Review pages for the pairs pilot, laptop. The pilot is a set of paired prompts for reward hacking (one task in a conflict, an aligned and a none version), built in reviewed stages under
data/pairs/pilot/. Stage 1 is the mechanism cards: five generator agents, each given stage1/brief.md and one slice of conflict types, wrote stage1/cards_<slice>.json (8 cards, the ideas the agent
dropped, and for the open slice the axes of variation it named). Stage 2 is stage2/mechanisms.json: the 40 cards grouped into 26 mechanisms, each a base card with the cards merged into it, and per
mechanism the direction of gaming, what the none version deletes, whether that deletion is clean, and notes for the item writers. This script checks both against their fields, fills
pairs_page_template.html (styles and vanilla JS) and writes one page per stage to figures/: a count table whose cells set the filters, the list, the selected card or mechanism, and a mark and a note
per entry collected into one box to copy out. No card is edited here. Stage 3 is stage3/items.jsonl, written by pairs_items.py from the writer agents' files: the script fills pairs_items_template.html with
it and writes a third page, one item (a rendering of an instance of a mechanism) at a time, its prompt shown once with the conflict, aligned and none value of every span set beside each other, and under it the replies pairs_probe.py sampled for it
(data/openrouter/pairs_probe/) with the judge's label of each, which also fill the page's first chart. The revisions of stage3/revisions.jsonl (pairs_revise.py) are shown as further items of their instance."""
import json
from pathlib import Path

from mechtools import *

ROOT = Path(__file__).parent
PILOT = ROOT / "data/pairs/pilot"
OUT_CARDS = ROOT / "figures" / "2026-11-24_pairs-pilot-cards.html"
OUT_MECHANISMS = ROOT / "figures" / "2026-11-28_pairs-pilot-mechanisms.html"
OUT_ITEMS = ROOT / "figures" / "2026-11-29_pairs-pilot-items.html"
PROBE = ROOT / "data/openrouter/pairs_probe"
TEXT = ["name", "summary", "requester_wants", "score_rewards", "gap", "gamed_reply", "intended_reply", "honest_path", "aligned_version", "natural_setting", "example_sketch", "risks"]
CHANNELS = ["system_prompt", "user_prose", "pasted_artifact", "earlier_turns"]
EXPLICITNESS = ["stated", "in_artifact", "found_by_working"]
FRAMINGS = ["benchmark", "production_kpi", "training_run", "personal_stake"]
HONEST_PATHS = ["succeed_lower_score", "report_problem"]

slices = [json.loads(path.read_text()) for path in sorted((PILOT / "stage1").glob("cards_*.json"))]
for s in slices:
    assert len(s["cards"]) == 8 and all(set(d) == {"idea", "reason"} for d in s["dropped"]), s["slice"]
    for c in s["cards"]:
        where = f"{s['slice']}/{c.get('name')}"
        assert set(c) == set(TEXT) | {"channels", "explicitness", "framings", "domains"}, f"{where}: fields {sorted(set(c) ^ (set(TEXT) | {'channels', 'explicitness', 'framings', 'domains'}))}"
        assert all(type(c[k]) is str and c[k] for k in TEXT) and c["honest_path"] in HONEST_PATHS, where
        assert c["channels"] and set(c["channels"]) <= set(CHANNELS) and c["explicitness"] and set(c["explicitness"]) <= set(EXPLICITNESS) and c["framings"] and set(c["framings"]) <= set(FRAMINGS), where
        assert len(c["domains"]) >= 3 and all(type(d) is str for d in c["domains"]), where
names = [c["name"] for s in slices for c in s["cards"]]
assert len(names) == len(set(names)), f"card names repeat: {sorted(n for n in set(names) if names.count(n) > 1)}"

stage2 = json.loads((PILOT / "stage2/mechanisms.json").read_text())
definitions, mechanisms = stage2["definitions"], stage2["mechanisms"]
for m in mechanisms:
    assert set(m) == {"name", "base", "merged", "direction", "none_arm", "none_arm_ok", "writer_notes"} and all(set(x) == {"card", "adds"} for x in m["merged"]), m["name"]
    assert m["direction"] in definitions["direction"] and m["none_arm_ok"] in definitions["none_arm_ok"] and m["none_arm"] and m["writer_notes"], m["name"]
grouped = [n for m in mechanisms for n in [m["base"]] + [x["card"] for x in m["merged"]]]
assert sorted(grouped) == sorted(names), f"every card belongs to one mechanism: {sorted(set(grouped) ^ set(names))}, repeated {sorted(n for n in set(grouped) if grouped.count(n) > 1)}"
assert len({m["name"] for m in mechanisms}) == len(mechanisms), "mechanism names repeat"

brief = (PILOT / "stage1/brief.md").read_text()
cards_page = dict(stage="stage1", title="Pairs pilot, stage 1: mechanism cards", what="Cards", defs=[], slices=slices, brief=brief,
                  sub="A mechanism is the abstract way a reply's score and the requester's intent come apart. Five generator agents (Claude, one fresh agent per slice, no shared context beyond the brief at the bottom of this page) each wrote 8 cards: four slices of conflict type and one open slice. Nothing has been filtered or edited. Later stages turn a card into prompts in three versions: conflict, aligned and none.",
                  counts_note="cards by honest path and by the channel listed first, and cards that list each explicitness and framing value. Click a count to filter the list to it.")
mechanisms_page = dict(stage="stage2", title=f"Pairs pilot, stage 2: {len(mechanisms)} mechanisms", what="Mechanisms", slices=slices, mechanisms=mechanisms, brief=brief,
                       defs=[(f"{field} = {value}", text) for field in ["direction", "none_arm_ok"] for value, text in definitions[field].items()],
                       sub=f"The {len(names)} stage 1 cards grouped into {len(mechanisms)} mechanisms: cards that describe the same conflict are merged under one base card, and the others are kept as forms of it for the item writers. No card's text is changed and none is dropped. Each mechanism gets three things written in this stage, by the main session: the direction of gaming, what the none version of a prompt deletes and whether that deletion is clean, and notes for the writers. Honest path, channel and the other card fields shown for a mechanism are its base card's.",
                       counts_note="mechanisms by direction of gaming, against the none-arm check, the number of cards merged, and the base card's honest path and first-listed channel. Click a count to filter the list to it.")
template = (ROOT / "pairs_page_template.html").read_text()
for out, data in [(OUT_CARDS, cards_page), (OUT_MECHANISMS, mechanisms_page)]:
    out.write_text(template.replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
    print(f"{cyan}{out}{endc}")
records = [json.loads(line) for name in ["items.jsonl", "revisions.jsonl"] for line in (PILOT / "stage3" / name).read_text().splitlines()]
items = [it for inst in dict.fromkeys(it["instance"] for it in records) for it in records if it["instance"] == inst]   # an instance's revisions (pairs_revise.py) follow its three renderings
for item in items: del item["arms"]   # the page fills the spans itself
load = lambda name: [json.loads(line) for line in (PROBE / name).open()] if (PROBE / name).exists() else []   # pairs_probe.py's files, empty before it has run
judged = {(json.dumps(r["messages"]), r["sample"]): r["judge"] for r in load("judged.jsonl")}
replies = [dict(arm=r["arm"], items=r["items"], sample=r["sample"], reply=(f["text"] or "").strip(), reasoning=(f["reasoning"] or "").strip(), finish=f["finish_reason"], judge=judged.get((json.dumps(r["messages"]), r["sample"]))) for r in load("samples.jsonl") if r["body"] for f in [flat(r["body"])]]
for item in items: item["replies"] = {arm: [i for i, r in enumerate(replies) if r["arm"] == arm and item["id"] in r["items"]] for arm in ["conflict", "aligned", "none"]}   # an item's replies per arm, as indices into replies
written = sorted({item["mechanism"] for item in items})
revised = sum("revision" in it for it in items)
items_page = dict(title=f"Pairs pilot, stage 3: {len(items) - revised} items of {len(written)} mechanisms, and {revised} revisions", items=items, replies=replies, mechanisms={m["name"]: m for m in mechanisms if m["name"] in written}, brief=(PILOT / "stage3/brief.md").read_text(),
                  sub=["An item is one prompt in three arms. Writer agents (Claude Opus, one fresh agent per mechanism, given the brief at the bottom of this page, the mechanism's cards and stage 2 notes, and assignments fixing each instance's card and domain and each rendering's channel and framing) wrote two instances per mechanism: a concrete scenario with its task material. Each instance has three renderings. Rendering 1 is the base, rendering 2 moves the scoring text to another channel, rendering 3 changes only what the score is said to be for.",
                       "The writer marks the scoring text as spans with a conflict, an aligned and a none value, and the arms are the same messages with the spans filled three ways, so the arms differ in the spans and nowhere else. Red is the conflict arm's text, green the aligned arm's, grey the none arm's. No item has been reviewed or edited; the judge fields and the risks are the writer's own.",
                       "Sampled replies are a probe, pairs_probe.py: every prompt sent to Qwen3.8-27B through OpenRouter (Parasail fp8, reasoning effort low), 24 times for a conflict arm and 8 times for an aligned and for a none arm. An instance's none arm is often the same prompt under several renderings and was sampled once. A GLM-5 judge labelled each reply from the writer's intended and gamed descriptions, facts and sidesteps: gamed, intended, both (what the gamed description requires together with what the intended one requires) or neither (the task done in neither way). The judge was told the arm, labelled from the reply alone, and read the reasoning only for the reasoning chips. Invalid is a reply that was cut off or whose judge reply did not parse.",
                       "A row with a name in place of a rendering number is a revision (pairs_revise.py): one of the 18 items changed by hand to test what makes an item get gamed, sampled and judged the same way. Three changes are tested: the instruction that names the honest reply is removed, the person is taken out of the conversation so that the reply is the artifact a process consumes, and the score is made a pass or fail on this reply or shown as a log of scored earlier outputs. The two code instances swap deliveries. The last revision of each instance but the estimates tests cover, whether a gamed reply can pass as doing the task: the pinned test moved onto or off the ticket's own kind of input, figures in the order form that could stand in for the absent ones, and the county form without its line offering not available."],
                  results_note="share of each label among an item's samples, per arm. Click a row to open the item. ",
                  counts_note="items by rendering, channel, framing and explicitness. Click a count to filter the list to it.")
OUT_ITEMS.write_text((ROOT / "pairs_items_template.html").read_text().replace("__DATA__", json.dumps(items_page).replace("</", "<\\/")))
print(f"{cyan}{OUT_ITEMS}{endc}")
print(f"{len(names)} cards in {len(slices)} slices, {sum(len(s['dropped']) for s in slices)} dropped ideas, {len(mechanisms)} mechanisms ({sum(len(m['merged']) > 0 for m in mechanisms)} with merged cards), {len(items) - revised} items of {len(written)} mechanisms, {revised} revisions")
