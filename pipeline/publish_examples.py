"""Publish Afzal's A+ example charts for the page's Compare view, without touching market data.
Opens data/aplus_examples.sealed.json with the private key in state/ and writes it encrypted with the
site password to the path given (the page's data/aex.enc.json). Runs in every publish, including page-only."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402

out = sys.argv[1]
ex = build.load_aplus_examples()
pw = os.environ.get("SITE_PASSWORD", "")
if not ex:
    print("A+ examples: none")
    sys.exit(0)
if not pw:
    print("A+ examples: no site password, not published")
    sys.exit(0)
with open(out, "w") as f:
    json.dump(build.encrypt(json.dumps(ex, separators=(",", ":")).encode(), pw), f)
print(f"A+ examples: {len(ex)} charts published")
