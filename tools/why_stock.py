#!/usr/bin/env python3
"""Why is a stock in / out of the Strong list? Uses the same rules as build.py and aplus.strength.
Symbols come from .github/probe-request.json {"why": {"market": "tw", "symbols": ["6925"]}}.
Logs yes / no checks and rule numbers only (no prices)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))
import numpy as np
import build, aplus
from build import MARKETS, td_get, log

req = json.load(open(".github/probe-request.json"))["why"]
market, cfg = req["market"], MARKETS[req["market"]]
if cfg.get("fx"):
    cfg["value_divisor"] = 1e6 * float(td_get("/exchange_rate", {"symbol": f"USD/{cfg['fx']}"})["rate"])
mic = next(iter(cfg["mics"]))
for sym in req["symbols"]:
    log(f"=== {sym} ===")
    st = td_get("/stocks", {"symbol": sym, "mic_code": mic}) or {}
    rows = st.get("data", []) if isinstance(st, dict) else []
    log(f"Listed on {mic}: {[(r.get('name'), r.get('type')) for r in rows] or 'NO'}")
    if cfg.get("boards"):
        s = {sym: {"symbol": sym, "mic": mic}}
        build.taiwan_boards(s)
        log(f"On TWSE / TPEx list: {s.get(sym, {}).get('x', 'NO (emerging board or not listed)')}")
    p = build.fetch_prices({sym: {"symbol": sym, "mic": mic}}).get(sym)
    if not p:
        log("No prices"); continue
    c, v = p["close"], p["volume"]
    n50 = min(50, len(c))
    val = float(np.mean(c[-n50:] * v[-n50:])) / cfg["value_divisor"]
    log(f"Bars: {len(c)} from {p['dates'][0]} to {p['dates'][-1]} | price floor ok: {c[-1] >= cfg['min_price']} | "
        f"50-day value {val:.1f} {cfg['value_unit']} (shown needs {cfg['group_min_value']}, rated {cfg['min_value']})")
    f = aplus.arrays(p["open"], p["high"], p["low"], p["close"], p["volume"])
    b = len(c) - 1
    for tf in ("d", "w", "m"):
        if tf == "d":
            ff, bb, dts = f, b, p["dates"]
        else:
            bars, _ = build.tf_series(p, None, tf)
            ff = aplus.arrays(bars["open"], bars["high"], bars["low"], bars["close"], bars["volume"]); bb = len(bars["dates"]) - 1; dts = bars["dates"]
        P = aplus.TF[tf]
        if bb < P["min_bars"]:
            log(f"[{tf}] too few candles: {bb + 1} (needs {P['min_bars'] + 1})"); continue
        p0 = aplus.base_start(ff, bb, look=P["base_look"], below150=P["below150"])
        if p0 is not None and not (P["base_min"] <= bb - p0 + 1 <= P["base_max"]):
            p0 = None
        pk = p0
        if pk is None:
            s0 = max(0, bb - P["peak"] + 1); pk = s0 + int(np.argmax(ff["h"][s0:bb + 1]))
        a = aplus.advance_stats(ff, bb, pk, look=P["adv_look"])
        g = aplus.giveback(ff, bb, pk, look=P["adv_look"])
        foot = bool(aplus._foot_run(ff, bb, pk)[3]) if P["foot"] else None
        res = aplus.strength(ff, bb, tf)
        # the working, as dates and ratios (no prices in the public log)
        h, l, cc = ff["h"], ff["l"], ff["c"]
        s0 = max(0, pk - P["adv_look"]); a0 = s0 + int(np.argmin(l[s0:pk + 1])); m0 = pk + int(np.argmin(cc[pk:bb + 1]))
        up, dn = h[pk] / l[a0], h[pk] / cc[m0]
        log(f"[{tf}] WORKING: advance low = low of {dts[a0]} | top = high of {dts[pk]} | deepest close since the top = {dts[m0]}"
            f" | rise top/low = {up:.3f}x (+{(up - 1):.0%}) | fall top/deepest close = {(1 - 1 / dn):.1%}"
            f" | ln(rise) {np.log(up):.4f}, ln(fall) {np.log(dn):.4f} -> giveback {np.log(dn) / np.log(up):.1%}"
            f" | latest close vs top {(cc[bb] / h[pk] - 1):+.1%} | avg range used {(a or {}).get('adr', float('nan')):.2%} ->"
            f" {(up - 1):.3f} / {(a or {}).get('adr', float('nan')):.4f} = {(a or {}).get('units', 0):.1f} ranges")
        log(f"[{tf}] base: {'yes, ' + str(bb - p0) + ' candles' if p0 is not None else 'no'} | advance "
            f"{(a or {}).get('units', 0):.1f} ranges (needs {aplus.ADV['min_units']}) | giveback "
            f"{g:.0%} (max {aplus.ADV['max_giveback']:.0%}) | volume footprint {foot} | STRONG: {res['ok']}")
