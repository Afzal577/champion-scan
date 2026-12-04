"""File Afzal's Setup marks (the text from the page's Send marks) for the scan.
Usage: python tools/file_marks.py < pasted.txt   (the text holds the full current set for that market)
Lines: "YYYY-MM-DD SYM great|good|invalid" and, for invalid, optionally " | his comment".
Writes data/feedback/marks_<m>.json (plain, gitignored) and data/feedback/marks_<m>.sealed.json (committed:
sealed for the pipeline's public key, since the repo is public and the comments are his own notes)."""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUB = os.environ.get("SEAL_PUB", "/home/claude/aplus/theme_pub.pem")
SEAL = os.environ.get("SEAL_PY", "/home/claude/private/seal.py")

txt = sys.stdin.read().strip().splitlines()
m = "in" if "· India ·" in txt[0] else "us"
out = {"great": [], "good": [], "invalid": []}
for line in txt[1:]:
    head, _, note = line.partition(" | ")
    p = head.split()
    if len(p) >= 3 and re.match(r"\d{4}-\d{2}-\d{2}$", p[0]) and p[2] in out:
        row = [p[0], p[1]]
        if p[2] == "invalid" and note.strip():
            row.append(note.strip())
        out[p[2]].append(row)
base = os.path.join(ROOT, "data", "feedback", f"marks_{m}")
os.makedirs(os.path.dirname(base), exist_ok=True)
with open(base + ".json", "w") as f:
    json.dump({k: sorted(v) for k, v in out.items()}, f, indent=1, ensure_ascii=False)
subprocess.run([sys.executable, SEAL, PUB, base + ".json", base + ".sealed.json"], check=True)
nc = sum(len(r) > 2 for r in out["invalid"])
print(f"{m}: {len(out['great'])} great, {len(out['good'])} good, {len(out['invalid'])} invalid ({nc} with comments)")
