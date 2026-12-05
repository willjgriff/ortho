"""Writes e36.txt (the tab text), chunks/req<i>.json (insertText requests of at most about 6,500 characters each, the index line in the last) and styles.json (md2docs.py's style requests) for the new tab:
python docent_analyses/2026-12-07_13-10-00_mbpp-sampled/log/docs.py <tab id> <Experiments tab last index> from the repo root, after build.py."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path("docent_analyses/2026-12-07_13-10-00_mbpp-sampled/log")
tab, last = sys.argv[1], int(sys.argv[2])
reqs = json.loads(subprocess.run([sys.executable, "acts/dom_hunt/refit/scripts/md2docs.py", str(HERE / "e36.md"), tab], capture_output=True, text=True, check=True).stdout)
text = reqs[0]["insertText"]["text"]
(HERE / "e36.txt").write_text(text)
(HERE / "styles.json").write_text(json.dumps(reqs[1:]))
chunks = [""]
for l in text.split("\n")[:-1]:
    if len(chunks[-1]) + len(l) > 6500 and chunks[-1]: chunks.append("")
    chunks[-1] += l + "\n"
assert "".join(chunks) == text
(HERE / "chunks").mkdir(exist_ok=True)
for f in (HERE / "chunks").glob("*"): f.unlink()
for i, c in enumerate(chunks):
    req = [{"insertText": {"text": c, "location": {"index": 1, "tabId": tab}} if i == 0 else {"text": c, "endOfSegmentLocation": {"tabId": tab}}}]
    if i == len(chunks) - 1: req.append({"insertText": {"text": "\n" + (HERE / "index_line.txt").read_text().strip(), "location": {"index": last - 1, "tabId": "t.wgdpws2ool9p"}}})
    (HERE / "chunks" / f"req{i}.json").write_text(json.dumps(req, ensure_ascii=False))
print(len(text), "characters,", len(text.encode("utf-16-le")) // 2, "utf-16 units,", len(chunks), "chunks", [len(c) for c in chunks], len(reqs) - 1, "style requests")
print("non-ascii:", sorted({ch for ch in text if ord(ch) > 127}))
