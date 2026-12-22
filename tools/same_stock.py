#!/usr/bin/env python3
"""Are these symbols the same stock on Twelve Data? Symbols come from .github/probe-request.json
{"same": {"market": "in", "symbols": ["HEG", "HEGAM"]}}. Logs dates, match counts and ratios only (no prices)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))
import numpy as np
import build
from build import MARKETS, td_get, log

req = json.load(open(".github/probe-request.json"))["same"]
mic = next(iter(MARKETS[req["market"]]["mics"]))
P = build.fetch_prices({s: {"symbol": s, "mic": mic} for s in req["symbols"]})
for s in req["symbols"]:
    st = td_get("/stocks", {"symbol": s, "mic_code": mic}) or {}
    log(f"{s}: listed as {[(r.get('name'), r.get('type')) for r in st.get('data', [])] or 'NO'}")
    p = P.get(s)
    log(f"{s}: " + (f"{len(p['dates'])} bars, {p['dates'][0]} to {p['dates'][-1]}" if p else "no prices"))
have = [s for s in req["symbols"] if s in P]
for i, a in enumerate(have):
    for b in have[i + 1:]:
        A = dict(zip(P[a]["dates"], zip(P[a]["close"], P[a]["volume"]))); B = dict(zip(P[b]["dates"], zip(P[b]["close"], P[b]["volume"])))
        days = sorted(set(A) & set(B))
        log(f"{a} vs {b}: {len(days)} shared days; only {a} {len(set(A) - set(B))}, only {b} {len(set(B) - set(A))}")
        for n in (len(days), 250, 60, 31, 10):
            d = days[-n:]
            r = np.array([A[x][0] / B[x][0] for x in d]); v = np.array([A[x][1] == B[x][1] for x in d])
            log(f"  last {len(d)}: close within 0.5% on {(abs(r - 1) < .005).sum()}, volume equal on {v.sum()}, ratio {r.min():.3f} to {r.max():.3f}")
        log("  last 45 days, close ratio: " + " ".join(f"{x[5:]}={A[x][0] / B[x][0]:.3f}" for x in days[-45:]))
