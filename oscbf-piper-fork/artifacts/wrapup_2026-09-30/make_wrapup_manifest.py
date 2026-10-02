"""Wrap-up freeze manifest (d2-v1 format): sha256 of every file under every results/artifacts root NOT already covered by an
earlier freeze manifest. Idempotent; re-run after W1 to refresh the vel15_rl root. Run from /mnt/data."""
import json, hashlib, os, sys, time
from pathlib import Path
prev = ["isaac_so_arm101/FREEZE_D2_2026-09-16_manifest.json", "isaac_so_arm101/FREEZE_D2_2_2026-09-16_manifest.json"]
covered = set()
for p in prev:
    if Path(p).exists():
        covered |= set(json.load(open(p))["roots"].keys())
roots = []
for base in ["isaac_so_arm101/p3_results", "oscbf-piper-fork/artifacts"]:
    for d in sorted(Path(base).iterdir()):
        if d.is_dir() and not d.is_symlink() and str(d) not in covered:
            roots.append(d)
loose = [p for p in sorted(Path("oscbf-piper-fork/artifacts").iterdir()) if p.is_file()]
def h(p):
    s = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): s.update(b)
    return s.hexdigest()
out = {"frozen_at": "2026-09-30", "git_tag": "project-wrapup-2026-09-30 (pending)", "commit": "(pending)",
       "covers": "every p3_results/ and artifacts/ root not listed in " + ", ".join(prev), "roots": {}, "docs": {}, "totals": {}}
nf = nb = 0; t0 = time.time()
for r in roots:
    files = sorted(p for p in r.rglob("*") if p.is_file() and not p.is_symlink())
    d = {}
    for p in files:
        d[str(p.relative_to(r))] = h(p); nb += p.stat().st_size
    out["roots"][str(r)] = {"n_files": len(files), "sha256": d}; nf += len(files)
    print(f"{len(files):6d}  {r}", flush=True)
for p in loose:
    out["docs"][str(p)] = h(p); nf += 1; nb += p.stat().st_size
for p in ["isaac_so_arm101/PROJECT_STATE_FINAL_2026-09-30.md", "isaac_so_arm101/VEL15_RL_PREREG_2026-09-17.md",
          "isaac_so_arm101/VEL15_RL_PREREG_AMENDMENT_1_2026-09-30.md", "isaac_so_arm101/FIRST_STOP_V1_VEL15_PREREG_2026-09-17.md",
          "isaac_so_arm101/FK_MASK_PREREG_2026-09-16.md", "isaac_so_arm101/FK_MASK_PREREG_AMENDMENT_1_2026-09-17.md",
          "isaac_so_arm101/PERCEPTION_SPEC_V1.md", "isaac_so_arm101/PERCEPTION_SPEC_V1.json", "isaac_so_arm101/PERCEPTION_SPEC_V1_contract.json"]:
    if Path(p).exists(): out["docs"][p] = h(p); nf += 1; nb += Path(p).stat().st_size
out["totals"] = {"n_files": nf, "bytes": nb, "n_roots": len(roots), "seconds": round(time.time() - t0, 1)}
json.dump(out, open("isaac_so_arm101/FREEZE_WRAPUP_2026-09-30_manifest.json", "w"), indent=1)
print(json.dumps(out["totals"]))
