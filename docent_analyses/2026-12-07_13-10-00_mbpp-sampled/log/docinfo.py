"""python acts/provider_check/log/docinfo.py <saved read_doc json> [tab id] [source txt]: the doc's revision, the last experiment tabs, the Experiments tab's last index and, for a tab id, its text length and whether it equals the source."""
import json
import sys
from pathlib import Path

d = json.load(open(sys.argv[1]))["content"]
print("revision", d["revisionId"])
def text_of(tab): return "".join(e.get("textRun", {}).get("content", "") for c in tab["documentTab"]["body"]["content"] for e in c.get("paragraph", {}).get("elements", []))
def walk(tabs):
    for tab in tabs:
        p, body = tab["tabProperties"], tab["documentTab"]["body"]["content"]
        if p["title"] == "Experiments": print("Experiments", p["tabId"], "last index", body[-1]["endIndex"], "| tail:", repr(text_of(tab)[-700:]))
        if p["title"][:1] == "E" and p["title"][1:3].isdigit() and int(p["title"][1:3]) >= 28: print(p["tabId"], repr(p["title"]), "end", body[-1]["endIndex"])
        if len(sys.argv) > 3 and p["tabId"] == sys.argv[2]:
            want, got = Path(sys.argv[3]).read_text(), text_of(tab)
            print("tab text", len(got), "source", len(want), "equal", got == want or got == want + "\n", "end", body[-1]["endIndex"])
        walk(tab.get("childTabs", []))
walk(d["tabs"])
