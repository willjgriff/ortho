"""sweep/mission_nanbeige_dirs.md: every file of /root/nd_out/stage/<what>/ must be in the HF repo under nanbeige_dirs/<what>/ (private: the private repo, nanbeige_dirs/refusal/) with the
same size. Root only (reads the upload token into this process). Prints VERIFY_OK or the missing files. Usage: /venv/main/bin/python scripts/nanbeige_dirs_verify_upload.py [what ...]"""
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi
env = dict(line.strip().split("=", 1) for line in Path("/root/.config/rhablation/upload.env").read_text().splitlines() if "=" in line and not line.startswith("#"))
env = {k: v.strip().strip('"').strip("'") for k, v in env.items()}
api = HfApi(token=env["HF_TOKEN"])
STAGE = Path(os.environ.get("NG_OUTROOT", "/root/nd_out")) / "stage"
DEST = os.environ.get("NG_DEST", "nanbeige_dirs")
whats = sys.argv[1:] or sorted(p.name for p in STAGE.iterdir() if p.is_dir())
bad = 0
for what in whats:
    repo, prefix = (env["HF_PRIVATE_REPO"], f"{DEST}/refusal") if what == "private" else (env["HF_UPLOAD_REPO"], f"{DEST}/{what}")
    local_dir = STAGE / what
    local = {str(p.relative_to(local_dir)): p.stat().st_size for p in local_dir.rglob("*") if p.is_file()} if local_dir.exists() else {}
    if not local: print(f"{what}: nothing staged"); continue
    try: remote = {f.path[len(prefix) + 1:]: f.size for f in api.list_repo_tree(repo, repo_type="dataset", path_in_repo=prefix, recursive=True) if getattr(f, "size", None) is not None}
    except Exception as e: remote = {}; print(f"{what}: listing failed: {e!r}")
    miss = [k for k, v in local.items() if remote.get(k) != v]
    bad += len(miss)
    print(f"{what}: {len(local) - len(miss)}/{len(local)} files verified" + (f"; missing or different: {miss[:5]}" if miss else ""))
print("VERIFY_OK" if bad == 0 else f"VERIFY_FAILED {bad}")
