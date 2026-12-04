"""Publish Afzal's A+ example charts for the page's Compare view, and his filed Setup marks, without touching
market data. Opens data/aplus_examples.sealed.json with the private key in state/ and writes it encrypted with the
site password to the path given (the page's data/aex.enc.json); writes data/feedback/marks_<m>.json encrypted
next to it as marks_<m>.enc.json. Runs in every publish, including page-only."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402

out = sys.argv[1]
ex = build.load_aplus_examples()
pw = os.environ.get("SITE_PASSWORD", "")
if pw:
    for m in ("us", "in"):
        mk = build.load_marks(m)
        if mk:
            with open(os.path.join(os.path.dirname(out), f"marks_{m}.enc.json"), "w") as f:
                json.dump(build.encrypt(json.dumps(mk, separators=(",", ":")).encode(), pw), f)
            print(f"Setup marks {m}: {len(mk['aplus'])} A+, {len(mk['good'])} good, {len(mk['poor'])} poor, {sum(len(v) for v in mk['seen'].values())} seen")
if not ex:
    print("A+ examples: none")
    sys.exit(0)
if not pw:
    print("A+ examples: no site password, not published")
    sys.exit(0)
with open(out, "w") as f:
    json.dump(build.encrypt(json.dumps(ex, separators=(",", ":")).encode(), pw), f)
print(f"A+ examples: {len(ex)} charts published")
