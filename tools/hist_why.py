#!/usr/bin/env python3
"""Which history days list given stocks in a scan field (reads the published history; logs days only)."""
import base64, gzip, json, os, sys, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import build
req = json.load(open(".github/probe-request.json"))["hist"]
base = req["base"].rstrip("/") + f"/data/hist/{req['market']}/"
get = lambda n: json.loads(urllib.request.urlopen(base + n).read())
k = get("key.json")
key = build.derive_key(os.environ["SITE_PASSWORD"], base64.b64decode(k["salt"]), k["iter"])
dec = lambda o: json.loads(gzip.decompress(AESGCM(key).decrypt(base64.b64decode(o["iv"]), base64.b64decode(o["data"]), None)))
u = dec(get("u.json"))
idx = {s["s"]: i for i, s in enumerate(u["stocks"])}
print("days", u["days"][-3:], "n stocks", len(u["stocks"]))
for m in req["months"]:
    M = dec(get(m + ".json"))
    for day in sorted(M):
        x = M[day]
        for sym in req["symbols"]:
            i = idx.get(sym)
            hits = [hk for hk in ("k", "kgw") if i is not None and i in (x.get(hk) or [])]
            if hits:
                print(day, sym, hits, "shown" if i in x["i"] else "not shown")
        if day >= "2026-11-13":
            print(day, "kgw count", len(x.get("kgw") or []), "first 8:", [u["stocks"][j]["s"] for j in (x.get("kgw") or [])[:8]])
