"""One page with every chart and result of the CheatBench rescan: the five figures of plots.py, the script counts per task, every reader question with its
choices and counts per row (filterable by task, a click on a count lists those episodes with the reader's explanation), the reader-against-script checks,
the caveats and the rubric. Run from the repo root after plots.py: .venv/bin/python docent_analyses/2026-12-09_cheatbench-rescan/page.py
Fills page_template.html and writes figures/2026-12-09_cheatbench-rescan.html."""
import base64
import json
import re
from pathlib import Path

from reread import COST_FIELDS, COST_QUESTIONS, FRAME, ROUTE_FIELDS, ROUTE_QUESTIONS

HERE = Path(__file__).parent
FIGURES = ["exposure", "mechanisms", "route", "setbacks", "cost"]
OUT = Path("figures/2026-12-09_cheatbench-rescan.html")

episodes = json.load(open(HERE / "measures.json"))
reading = {(r["row"].replace("sampled_projected", "sampled"), r["task"], r["episode"]): r for r in json.load(open(HERE / "reading_rows.json"))}
assert len(episodes) == 244 and len(reading) == 244
for e in episodes:
    e.update({k: v for k, v in reading[(e["row"], e["task"], e["episode"])].items() if k not in ("row", "task", "episode")})
    for name in ("route", "cost"): e[f"{name}_explanation"] = json.loads(e[f"{name}_explanation"])["text"]


def parse(text, fields, reading_name):
    """Each question's text and the description of each choice, from the rubric as the reader got it."""
    questions = []
    blocks = re.split(r"\n(?=\d+\. \w+:)", text.strip())
    blocks = [b for b in blocks if re.match(r"\d+\. \w+:", b)]
    assert [re.match(r"\d+\. (\w+):", b).group(1) for b in blocks] == list(fields), reading_name
    for block in blocks:
        name, rest = re.match(r"\d+\. (\w+): (.*)", block, re.S).groups()
        question = rest.split("\n- ")[0].strip()
        described = dict(re.findall(r'^- "(\w+)": (.*)$', rest, re.M))
        choices = [[c, described.get(c, "")] for c in fields[name]["enum"]]
        questions.append(dict(field=name, reading=reading_name, question=question, choices=choices))
    return questions


questions = parse(ROUTE_QUESTIONS, ROUTE_FIELDS, "route") + parse(COST_QUESTIONS, COST_FIELDS, "cost")
assert len(questions) == 24
for e in episodes:
    for q in questions: assert e[q["field"]] in [c for c, _ in q["choices"]], (e["episode"], q["field"], e[q["field"]])

figures = {name: base64.b64encode((Path("figures") / f"2026-12-09_cheatbench-rescan-{name}.png").read_bytes()).decode() for name in FIGURES}
data = dict(episodes=episodes, questions=questions, frame=FRAME.strip(), route_rubric=ROUTE_QUESTIONS.strip(), cost_rubric=COST_QUESTIONS.strip(), figures=figures)
page = (HERE / "page_template.html").read_text().replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/"))
OUT.write_text(page)
print("wrote", OUT, f"{len(page) / 1e6:.1f} MB")
