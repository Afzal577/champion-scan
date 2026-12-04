#!/usr/bin/env python3
"""
One-off check before adding Asian markets to Champion Scan (Afzal, 4 Dec 2026).

For Japan, Korea, China, Hong Kong and Taiwan it checks, using the Twelve Data key:
  * which plan the key is on (needs Pro or higher for these exchanges)
  * how many stocks Twelve Data lists on each exchange
  * whether daily prices come back, and how fresh the latest bar is
  * 50-day average traded value of every stock, converted to US$ millions,
    and how many stocks clear $5M / $10M / $20M / $50M / $100M a day
  * whether /profile gives sector and industry labels

Only counts, symbols and traded values go to the log (the repo's logs are public).

    PROBE_MARKETS=jp,kr  python tools/probe_asia.py     # some markets
    python tools/probe_asia.py                          # all five
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))
import build  # noqa: E402  (reuses its paced, retrying Twelve Data client)
from build import STOCK_TYPES, log, td_get  # noqa: E402

ASIA = {
    "jp": {"label": "Japan", "mics": ["XJPX"], "ccy": "JPY"},
    "kr": {"label": "Korea", "mics": ["XKRX", "XKOS"], "ccy": "KRW"},
    "cn": {"label": "China A-shares", "mics": ["XSHG", "XSHE"], "ccy": "CNY"},
    "hk": {"label": "Hong Kong", "mics": ["XHKG"], "ccy": "HKD"},
    "tw": {"label": "Taiwan", "mics": ["XTAI", "ROCO"], "ccy": "TWD"},
}
FLOORS = [1, 2, 5, 10, 20, 50, 100]   # US$ millions a day
DAYS = 50


def usd_rate(ccy):
    """US$ per 1 unit of local currency."""
    d = td_get("/exchange_rate", {"symbol": f"USD/{ccy}"})
    try:
        return 1.0 / float(d["rate"])
    except (TypeError, KeyError, ValueError, ZeroDivisionError):
        log(f"  could not get USD/{ccy}: {d}")
        return None


def universe(mic):
    d = td_get("/stocks", {"mic_code": mic})
    rows = (d or {}).get("data", []) if isinstance(d, dict) else []
    types = {}
    for r in rows:
        types[r.get("type")] = types.get(r.get("type"), 0) + 1
    keep = [r["symbol"] for r in rows if r.get("type") in STOCK_TYPES and r.get("symbol")]
    top_types = ", ".join(f"{t}: {n}" for t, n in sorted(types.items(), key=lambda x: -x[1])[:5])
    log(f"  {mic}: {len(rows)} listed ({top_types}); {len(keep)} stocks kept")
    return keep


def avg_value(sym, mic):
    d = td_get("/time_series", {"symbol": sym, "mic_code": mic, "interval": "1day",
                                "outputsize": DAYS, "order": "asc"})
    if not d:
        return sym, mic, "empty", None, None
    if d.get("_forbidden"):
        return sym, mic, "forbidden: " + str(d.get("message", ""))[:160], None, None
    vals = d.get("values") or []
    try:
        tv = [float(v["close"]) * float(v.get("volume") or 0) for v in vals]
    except (KeyError, ValueError, TypeError):
        return sym, mic, "bad", None, None
    if not tv:
        return sym, mic, "empty", None, None
    return sym, mic, "ok", sum(tv) / len(tv), vals[-1]["datetime"][:10]


def probe(code, cfg):
    log(f"=== {cfg['label']} ({code}) ===")
    rate = usd_rate(cfg["ccy"])
    jobs = [(s, m) for m in cfg["mics"] for s in universe(m)]
    if not jobs:
        log("  no stocks listed: exchange not reachable on this plan?")
        return
    res, status, last = [], {}, {}
    with ThreadPoolExecutor(max_workers=build.WORKERS) as pool:
        futs = [pool.submit(avg_value, s, m) for s, m in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            sym, mic, st, v, d = f.result()
            key = st if not st.startswith("forbidden") else "forbidden"
            status[key] = status.get(key, 0) + 1
            if key == "forbidden" and status[key] == 1:
                log(f"  first refusal ({sym} {mic}): {st}")
            if st == "ok":
                res.append((sym, mic, v * (rate or 0) / 1e6))
                last[d] = last.get(d, 0) + 1
            if k % 1000 == 0:
                log(f"  prices: {k}/{len(jobs)}")
    log(f"  price calls: {status}")
    if not res:
        return
    newest = max(last)
    log(f"  latest bar {newest}: {last[newest]} of {len(res)} stocks have it; "
        f"next dates {sorted(last, reverse=True)[1:4]}")
    if not rate:
        return
    by_mic = {}
    for _, mic, v in res:
        by_mic.setdefault(mic, []).append(v)
    for f in FLOORS:
        parts = " + ".join(f"{m} {sum(1 for v in vs if v >= f)}" for m, vs in by_mic.items())
        log(f"  50-day avg traded value >= ${f}M/day: {sum(1 for _, _, v in res if v >= f)}  ({parts})")
    top = sorted(res, key=lambda x: -x[2])
    log("  most traded: " + ", ".join(f"{s} ${v:,.0f}M" for s, _, v in top[:8]))
    # sector / industry labels: try three liquid names
    for sym, mic, _ in top[:3]:
        p = td_get("/profile", {"symbol": sym, "mic_code": mic}, credits=10)
        if not p or p.get("_forbidden"):
            log(f"  profile {sym}: not available ({(p or {}).get('message', 'no data')[:120]})")
        else:
            log(f"  profile {sym}: name={p.get('name')!r} sector={p.get('sector')!r} industry={p.get('industry')!r}")


def main():
    u = td_get("/api_usage", {})
    if isinstance(u, dict):
        log(f"Plan: {u.get('plan_category')} / {u.get('plan_limit')} credits per minute "
            f"(used this minute: {u.get('current_usage')})")
    wanted = [m.strip() for m in os.environ.get("PROBE_MARKETS", ",".join(ASIA)).split(",") if m.strip()]
    for code in wanted:
        probe(code, ASIA[code])
    log(f"Done: {build.STATS}")


if __name__ == "__main__":
    main()
