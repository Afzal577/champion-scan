"""Live refresh in market hours (his ask, 14 Dec 2026: "going live", 15-minute delay is fine).

Started once per market session (.github/workflows/live.yml). Every 15 minutes until the close it:
  1. gets a Twelve Data quote for every rated stock (one credit per stock, batched by exchange),
  2. adds today's unfinished candle to the daily candles saved by the last nightly update (state/live_base_<m>.pkl),
  3. works out the price, Day %, Week %, RS 5D..12M, the SMA / ADR columns and the Big Gainers / Big Losers /
     Big Gainers Weekly flags again with the nightly code (build.compute, scans.apply),
  4. encrypts the result with the site password and pushes it, as the only file, to the branch live-<m>.
The page reads that file and lays it over the nightly data. Liquidity (Avg Vol), sectors, themes, Base Watch and
history stay as the nightly update left them. Nothing here touches the published site or the cache.

The repository is public, so the log shows counts and times only, never prices or symbols.
"""
import argparse
import datetime as dt
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import scans  # noqa: E402

from build import log  # noqa: E402

SESSIONS = {   # exchange time zone, open, close (local)
    "in": ("Asia/Kolkata", dt.time(9, 15), dt.time(15, 30)),
    "us": ("America/New_York", dt.time(9, 30), dt.time(16, 0)),
}
FIRST_AFTER = 5     # first refresh this many minutes after the open
LAST_AFTER = 5      # last refresh this many minutes after the close (catches the closing prices)
EARLY = 40          # a run started up to this many minutes before the open waits for it
EVERY = 15          # minutes between refreshes (on the quarter hour)
MAX_RUN = 335       # minutes; GitHub stops a job at 6 hours, so stop cleanly and let the next start take over
BATCH = 100         # symbols per quote request
MODE = ["quote"]    # "quote" (/quote) or "series" (/time_series, last 2 daily candles) if quotes lag a day
FIELDS = ["c", "d1", "w1", "r5", "r21", "r42", "r3", "r6", "r9", "r12", "adr"] + \
    [f"{p}{n}" for n in build.SMA_SCAN for p in ("ma", "mu", "mk")] + ["bo", "bd", "bgw"]


def session(market, now):
    tz, o, c = SESSIONS[market]
    loc = now.astimezone(ZoneInfo(tz))
    day = loc.date()
    open_ = dt.datetime.combine(day, o, ZoneInfo(tz))
    close = dt.datetime.combine(day, c, ZoneInfo(tz))
    return day, open_, close


AUTO = ("us",)   # markets the scheduled starts refresh; India is off until a source has today's NSE prices (14 Dec 2026)


def pick_market(now):
    for m in AUTO:
        day, o, c = session(m, now)
        if day.weekday() < 5 and o - dt.timedelta(minutes=EARLY) <= now <= c + dt.timedelta(minutes=LAST_AFTER):
            return m
    return None


def load_base(market):
    path = os.path.join(build.STATE_DIR, f"live_base_{market}.pkl")
    with open(path, "rb") as f:
        base = pickle.load(f)
    for p in base["prices"].values():
        for k in ("open", "high", "low", "close", "volume"):
            p[k] = np.asarray(p[k], float)
    return base


def get_quotes(base, syms=None):
    """{symbol: quote} for every base stock (or just syms) that answered, batched by exchange code."""
    by_mic = {}
    for sym in (syms if syms is not None else base["stocks"]):
        st = base["stocks"][sym]
        by_mic.setdefault(st["mic"], []).append(sym)
    out, odd = {}, 0
    for mic, syms in by_mic.items():
        for i in range(0, len(syms), BATCH):
            chunk = syms[i:i + BATCH]
            if MODE[0] == "series":
                data = build.td_get("/time_series", {"symbol": ",".join(chunk), "mic_code": mic, "interval": "1day",
                                                     "outputsize": 2}, credits=len(chunk))
            else:
                data = build.td_get("/quote", {"symbol": ",".join(chunk), "mic_code": mic}, credits=len(chunk))
            if not isinstance(data, dict) or data.get("_forbidden"):
                continue
            if len(chunk) == 1 and ("close" in data or "values" in data):
                data = {chunk[0]: data}
            for sym in chunk:
                q = data.get(sym)
                if MODE[0] == "series" and isinstance(q, dict) and q.get("values"):
                    v = q["values"][0]   # newest first
                    q = {"datetime": v.get("datetime"), "open": v.get("open"), "high": v.get("high"), "low": v.get("low"),
                         "close": v.get("close"), "volume": v.get("volume")}
                if isinstance(q, dict) and q.get("status") != "error" and q.get("close") not in (None, ""):
                    out[sym] = q
                elif q is None:
                    odd += 1
    if odd and not out:
        log(f"  quotes came back in an unexpected shape ({odd} symbols missing from the answers)")
    return out


def num(x, default=None):
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def with_today(base, quotes, day):
    """Daily candles with today's candle from the quotes (added, or replacing a today candle already there)."""
    iso = day.isoformat()
    prices, n_today = {}, 0
    for sym, p in base["prices"].items():
        q = quotes.get(sym)
        if not q or str(q.get("datetime", ""))[:10] != iso:
            continue   # no trade today yet (or no answer): left out of this refresh
        c = num(q.get("close"))
        if not c or c <= 0:
            continue
        o, h, l = num(q.get("open"), c), num(q.get("high"), c), num(q.get("low"), c)
        v = num(q.get("volume"), 0.0) or 0.0
        h, l = max(h, o, c), min(l, o, c)
        dates = list(p["dates"])
        arrs = {k: p[k] for k in ("open", "high", "low", "close", "volume")}
        if dates and dates[-1] >= iso:   # the base already has today (a nightly run in market hours): replace it
            keep = int(np.searchsorted(np.array(dates), iso, side="left"))
            dates = dates[:keep]
            arrs = {k: a[:keep] for k, a in arrs.items()}
        new = {"open": o, "high": h, "low": l, "close": c, "volume": v}
        prices[sym] = {"dates": dates + [iso], **{k: np.append(a, new[k]) for k, a in arrs.items()}}
        n_today += 1
    return prices, n_today


def refresh(market, base, day):
    t0 = time.monotonic()
    credits0 = build.STATS["credits"]
    quotes = get_quotes(base)
    prices, n_today = with_today(base, quotes, day)
    if not prices:
        return None, len(quotes), 0
    cfg = {**build.MARKETS[market], "_market": market, "min_price": 0.0, "min_value": -1.0}   # same stocks as the nightly list
    stocks = {s: base["stocks"][s] for s in prices}
    rows, latest = build.compute(stocks, prices, cfg)
    scans.apply(prices, rows, [], [], [], latest)
    out = []
    for r in rows:
        x = {"s": r["s"]}
        for k in FIELDS:
            if r.get(k) is not None:
                x[k] = r[k]
        p = prices[r["s"]]
        x["o"], x["h"], x["l"] = (round(float(p[k][-1]), 2) for k in ("open", "high", "low"))
        x["q"] = int(p["volume"][-1])
        out.append(x)
    now = dt.datetime.now(dt.timezone.utc)
    payload = {"market": market, "base": base["asOf"], "asOf": day.isoformat(),
               "at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "rows": out}
    log(f"Refresh {market}: {len(quotes)} quotes, {n_today} traded today, {len(out)} rows, "
        f"{sum(1 for x in out if x.get('bo'))} Big Gainers, {build.STATS['credits'] - credits0} credits, "
        f"{time.monotonic() - t0:.0f}s")
    return payload, len(quotes), n_today


def publish(market, payload, password):
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode()
    enc = build.encrypt(body, password)
    repo, token = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_TOKEN")
    if not repo or not token:
        path = os.path.join(build.STATE_DIR, f"live_{market}.enc.json")
        json.dump(enc, open(path, "w"))
        log(f"  no GitHub token: wrote {path} only")
        return
    with tempfile.TemporaryDirectory() as d:
        json.dump(enc, open(os.path.join(d, f"{market}.enc.json"), "w"))
        run = lambda *a: subprocess.run(["git", *a], cwd=d, check=True, capture_output=True, text=True)
        run("init", "-q")
        run("checkout", "-q", "--orphan", f"live-{market}")
        run("add", f"{market}.enc.json")
        run("-c", "user.name=github-actions[bot]", "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com",
            "commit", "-q", "-m", f"Live prices {market} {payload['at']}")
        for attempt in range(4):   # one commit only, replaced each time, so the branch never grows
            r = subprocess.run(["git", "push", "-q", "-f", f"https://x-access-token:{token}@github.com/{repo}.git",
                                f"HEAD:refs/heads/live-{market}"], cwd=d, capture_output=True, text=True)
            if r.returncode == 0:
                log("  published")
                return
            time.sleep(5 * (attempt + 1))
        log("  publish failed (git push)")


def next_slot(now, close):
    """The next quarter hour, or the last refresh just after the close."""
    m = (now.minute // EVERY + 1) * EVERY
    nxt = now.replace(minute=0, second=0, microsecond=0) + dt.timedelta(minutes=m)
    last = close + dt.timedelta(minutes=LAST_AFTER)
    return min(nxt, last) if now < last else None


def probe_endpoints(market):
    """Which Twelve Data endpoints carry today's prices for this market (dates and times only in the log)."""
    base = load_base(market)
    busy = sorted(base["prices"], key=lambda k: -float(np.mean(base["prices"][k]["close"][-20:] * base["prices"][k]["volume"][-20:])))[:3]
    log(f"Probe {market} at {dt.datetime.now(dt.timezone.utc):%H:%M} UTC")
    for sym in busy:
        mic = base["stocks"][sym]["mic"]
        for path, extra in (("/time_series", {"interval": "1min", "outputsize": 1}), ("/time_series", {"interval": "5min", "outputsize": 1}),
                            ("/time_series", {"interval": "15min", "outputsize": 1}), ("/time_series", {"interval": "1h", "outputsize": 1}),
                            ("/time_series", {"interval": "1day", "outputsize": 1}), ("/quote", {"interval": "1min"}), ("/quote", {}),
                            ("/price", {}), ("/eod", {})):
            d = build.td_get(path, {"symbol": sym, "mic_code": mic, **extra})
            if not isinstance(d, dict):
                got = "no answer"
            elif d.get("_forbidden"):
                got = "not on this plan: " + str(d.get("message", ""))[:120]
            elif d.get("values"):
                got = f"newest bar {d['values'][0].get('datetime')}"
            else:
                got = f"datetime={d.get('datetime')} ts={d.get('timestamp') or d.get('last_quote_at')} open={d.get('is_market_open')} keys={sorted(d)[:12]}"
            log(f"  #{busy.index(sym) + 1} {path} {extra.get('interval', '')}: {got}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="auto", choices=["auto", *SESSIONS])
    ap.add_argument("--once", action="store_true", help="one refresh now, whatever the time (testing)")
    ap.add_argument("--probe", action="store_true", help="log which endpoints have today's prices (testing)")
    args = ap.parse_args()
    if args.probe:
        return probe_endpoints("in" if args.market == "auto" else args.market)
    password = os.environ.get("SITE_PASSWORD", "")
    if not build.API_KEY or not password:
        raise SystemExit("TWELVEDATA_API_KEY and SITE_PASSWORD are needed")
    start = dt.datetime.now(dt.timezone.utc)
    market = pick_market(start) if args.market == "auto" else args.market
    if not market:
        log("No market is open now (or about to open); nothing to do.")
        return
    day, open_, close = session(market, start)
    if not args.once and (day.weekday() >= 5 or start > close + dt.timedelta(minutes=LAST_AFTER)):
        log(f"{market}: the session is over for today; nothing to do.")
        return
    try:
        base = load_base(market)
    except OSError:
        log(f"{market}: no live base yet (the nightly update writes it); nothing to do.")
        return
    if base["asOf"] >= day.isoformat() and not args.once:
        log(f"{market}: the nightly data already has today's close; nothing to do.")
        return
    log(f"Live {market}: {len(base['stocks'])} stocks, nightly data of {base['asOf']}, session {open_:%H:%M}-{close:%H:%M} local")
    first = open_ + dt.timedelta(minutes=FIRST_AFTER)
    misses = 0
    while True:
        now = dt.datetime.now(dt.timezone.utc)
        if not args.once and now < first:
            wait = (first - now).total_seconds()
            log(f"Waiting {wait / 60:.0f} min for the open")
            time.sleep(wait)
            continue
        # a few of the busiest stocks first, so a holiday costs 50 credits a try, not a full refresh
        busy = sorted(base["prices"], key=lambda k: -float(np.mean(base["prices"][k]["close"][-20:] * base["prices"][k]["volume"][-20:])))[:50]
        probe = get_quotes(base, busy)
        today_ok = lambda pr: any(str(q.get("datetime", ""))[:10] == day.isoformat() for q in pr.values())
        if not today_ok(probe):
            seen = {}
            for q in probe.values():
                k = f"{str(q.get('datetime', ''))[:16]} open={q.get('is_market_open')}"
                seen[k] = seen.get(k, 0) + 1
            log(f"  {MODE[0]} dates in the answers: {seen}")
            if MODE[0] == "quote":   # quotes a day behind: try the daily candles instead
                MODE[0] = "series"
                probe = get_quotes(base, busy)
                log(f"  series probe: {sum(1 for q in probe.values() if str(q.get('datetime', ''))[:10] == day.isoformat())} of {len(probe)} dated today")
                if not today_ok(probe):
                    MODE[0] = "quote"
        if today_ok(probe):
            payload, n_quotes, n_today = refresh(market, base, day)
        else:
            payload, n_quotes, n_today = None, len(probe), 0
        if payload:
            publish(market, payload, password)
            misses = 0
        else:
            misses += 1
            log(f"Refresh {market}: {n_quotes} quotes, none dated today")
            if misses >= 3:   # an exchange holiday, or no live prices on this plan
                log(f"{market}: no prices dated today after 3 tries; stopping.")
                return
        if args.once:
            return
        now = dt.datetime.now(dt.timezone.utc)
        nxt = next_slot(now, close)
        if nxt is None:
            log(f"{market}: closed; last refresh done. {build.STATS['credits']} credits used.")
            return
        if (nxt - start).total_seconds() / 60 > MAX_RUN:
            log(f"{market}: stopping before GitHub's 6-hour limit; the next scheduled start carries on.")
            return
        time.sleep(max(0.0, (nxt - now).total_seconds()))


if __name__ == "__main__":
    try:
        main()
    except build.PlanError as e:
        log(str(e))
        sys.exit(1)
