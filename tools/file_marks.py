"""File Afzal's Setup marks (the text from the page's Send marks) into data/feedback/marks_<m>.json.
Usage: python tools/file_marks.py < pasted.txt   (the text holds the full current set for that market)"""
import json
import os
import re
import sys

txt = sys.stdin.read().strip().splitlines()
m = "in" if "· India ·" in txt[0] else "us"
out = {"great": [], "good": [], "invalid": []}
for line in txt[1:]:
    p = line.split()
    if len(p) >= 3 and re.match(r"\d{4}-\d{2}-\d{2}$", p[0]) and p[2] in out:
        out[p[2]].append([p[0], p[1]])
path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "feedback", f"marks_{m}.json")
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "w") as f:
    json.dump({k: sorted(v) for k, v in out.items()}, f, indent=1)
print(f"{m}: {len(out['great'])} great, {len(out['good'])} good, {len(out['invalid'])} invalid -> {path}")
