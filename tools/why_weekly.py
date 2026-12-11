#!/usr/bin/env python3
"""Big Gainers Weekly check for given stocks: per week, ratios and pass/fail (no prices logged).
.github/probe-request.json {"whyw": {"market": "in", "symbols": ["SUNCLAY"]}}"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))
import numpy as np
import build, scans
from build import MARKETS, log
req = json.load(open(".github/probe-request.json"))["whyw"]
cfg = MARKETS[req["market"]]
mic = next(iter(cfg["mics"]))
for sym in req["symbols"]:
    p = build.fetch_prices({sym: {"symbol": sym, "mic": mic}}).get(sym)
    if not p:
        log(f"{sym}: no prices"); continue
    dates = list(p["dates"])
    f = scans.breakout_weekly(dates, p["high"], p["low"], p["close"], p["volume"])
    log(f"{sym}: {len(dates)} bars {dates[0]}..{dates[-1]}; days passing since Sep 2026: {[d for d, x in zip(dates, f) if x and d >= '2026-09-01']}")
    for i in range(len(dates) - 60, len(dates)):
        log(f"  {dates[i]} vol_k={p['volume'][i] / max(1, np.mean(p['volume'][max(0, i - 49):i + 1])):.2f}x50d  up={p['close'][i] > p['close'][i - 1]}  pass={bool(f[i])}")
