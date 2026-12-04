"""File Afzal's Setup marks (the text from the page's Send marks) into data/feedback/marks_<m>.json.
Usage: python tools/file_marks.py < pasted.txt   (the text holds the full current set for that market)"""
import json
import os
import re
import sys

txt = sys.stdin.read().strip().splitlines()
head = txt[0]
m = "in" if "· India ·" in head else "us"
valid, poor, seen = [], [], {}
for line in txt[1:]:
    p = line.split()
    if not p:
        continue
    if p[0] == "seen" and len(p) >= 3:
        seen.setdefault(p[1], [])
        seen[p[1]] += [s for s in p[2:] if s not in seen[p[1]]]
    elif re.match(r"\d{4}-\d{2}-\d{2}$", p[0]) and len(p) >= 3:
        (valid if p[2] == "valid" else poor).append([p[0], p[1]])
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "feedback", f"marks_{m}.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    json.dump({"valid": sorted(valid), "poor": sorted(poor), "seen": {k: sorted(v) for k, v in sorted(seen.items())}}, f, indent=1)
print(f"{m}: {len(valid)} valid, {len(poor)} very poor, {sum(len(v) for v in seen.values())} seen -> {out}")
