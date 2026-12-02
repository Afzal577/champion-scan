"""Afzal's ribbon setup: a strong stock pauses near its highs, the 20/30-day SMA ribbon
(yellow SMA 20, orange SMA 30) rises up to meet price, and a strong green candle closes up
off the ribbon. The buy is that candle's close.

Calibrated on his marked examples (ASTS 2024-07-12, ONDS 2025-07-10, WYNN 2025-08-12,
BSOFT 2023-07-13, DELL 2026-04-16, HINDCOPPER 2025-12-12 and 2025-12-18).

Per stock and day:
  signal  the buy candle fired on that day
  5-day   setup in place and price is on the ribbon now, or the rising ribbon should reach
          the recent lows within 5 trading days if price holds still
  15-day  the same, 6 to 15 trading days away
"""
import numpy as np

P = dict(
    chg=0.03,        # buy candle: close at least 3% above the previous close
    cpos=0.65,       # ... closes in the top 35% of its range
    body=0.50,       # ... green body at least half the range
    touch=0.04,      # lowest low of the last 4 bars no more than 4% above the SMA 20
    under=-0.07,     # ... and no more than 7% below the SMA 30
    ribbon=-0.005,   # SMA 20 at or above SMA 30 (0.5% slack)
    slope=0.005,     # SMA 30 up at least 0.5% over 10 bars
    above=8,         # at least 8 of the previous 10 closes above the SMA 30
    adv=0.40,        # prior advance: 60-bar high at least 40% above the 6-month low
    nearhi=-0.15,    # close within 15% of the 60-bar high
    vol=0.90,        # buy candle volume at least 0.9x its 20-day average
    pause=-0.005,    # the day before was not a fresh 10-day closing high
    hold=-0.03,      # watch lists: close no more than 3% under the SMA 30
)

SIGNAL, D5, D15 = 1, 2, 3


def _sma(x, n):
    r = np.full(len(x), np.nan)
    if len(x) >= n:
        c = np.cumsum(np.insert(x, 0, 0.0))
        r[n - 1:] = (c[n:] - c[:-n]) / n
    return r


def _roll(x, n, fn):
    r = np.full(len(x), np.nan)
    if len(x) >= n:
        from numpy.lib.stride_tricks import sliding_window_view
        r[n - 1:] = fn(sliding_window_view(x, n), axis=1)
    return r


def _shift(x, k=1):
    r = np.full(len(x), np.nan)
    if k < len(x):
        r[k:] = x[:-k]
    return r


def features(o, h, l, c, v):
    o, h, l, c, v = (np.asarray(a, float) for a in (o, h, l, c, v))
    with np.errstate(divide="ignore", invalid="ignore"):
        s20, s30 = _sma(c, 20), _sma(c, 30)
        rng = np.maximum(h - l, 1e-12)
        lo4 = _roll(l, 4, np.min)
        f = {
            "s20": s20, "s30": s30,
            "chg": c / _shift(c) - 1,
            "cpos": (c - l) / rng,
            "body": (c - o) / rng,
            "brk5c": c / _shift(_roll(c, 5, np.max)) - 1,
            "touch20": lo4 / s20 - 1,
            "touch30": lo4 / s30 - 1,
            "vol20": v / _shift(_sma(v, 20)),
            "ribbon": s20 / s30 - 1,
            "s30slope": s30 / _shift(s30, 10) - 1,
            "adv": _shift(_roll(h, 60, np.max)) / _roll(l, 126, np.min) - 1,
            "nearhi": c / _shift(_roll(h, 60, np.max)) - 1,
            "above10": _shift(_sma((c > s30).astype(float), 10) * 10),
            "pause": _shift(c) / _shift(_roll(c, 10, np.max)) - 1,
            "gap3": _roll(l, 3, np.min) / s20 - 1,
            "rise": (s20 / _shift(s20, 5)) ** 0.2 - 1,     # SMA 20 growth per day, last 5 days
            "hold": c / s30 - 1,
        }
    return f


def _ok(x):
    return np.nan_to_num(x, nan=0).astype(bool)


def trend_ok(f, p=P):
    with np.errstate(invalid="ignore"):
        return _ok((f["ribbon"] >= p["ribbon"]) & (f["s30slope"] >= p["slope"]) & (f["above10"] >= p["above"])
                   & (f["adv"] >= p["adv"]) & (f["nearhi"] >= p["nearhi"]))


def signals(f, p=P):
    with np.errstate(invalid="ignore"):
        return trend_ok(f, p) & _ok(
            (f["chg"] >= p["chg"]) & (f["cpos"] >= p["cpos"]) & (f["body"] >= p["body"]) & (f["brk5c"] > 0)
            & (f["touch20"] <= p["touch"]) & (f["touch30"] >= p["under"]) & (f["vol20"] >= p["vol"]) & (f["pause"] <= p["pause"]))


def eta(f, p=P):
    """Trading days until the SMA 20 (rising at its recent pace) comes within `touch` of the
    last 3 bars' lowest low, if price holds still. 0 = already there."""
    gap, rise = f["gap3"], f["rise"]
    with np.errstate(divide="ignore", invalid="ignore"):
        days = np.where(gap <= p["touch"], 0.0,
                        np.where(rise > 0, np.log((1 + gap) / (1 + p["touch"])) / np.log1p(rise), np.inf))
    return np.where(np.isnan(gap) | np.isnan(rise), np.inf, days)


def classify(o, h, l, c, v, p=P):
    """Returns (code, days, gap) per bar: code 1 signal, 2 within 5 days, 3 within 15 days, 0 none."""
    f = features(o, h, l, c, v)
    sig = signals(f, p)
    with np.errstate(invalid="ignore"):
        watch = trend_ok(f, p) & _ok(f["hold"] >= p["hold"]) & ~sig
    d = eta(f, p)
    code = np.zeros(len(c), np.int8)
    code[watch & (d <= 5)] = D5
    code[watch & (d > 5) & (d <= 15)] = D15
    code[sig] = SIGNAL
    return code, d, f["gap3"]


def run(prices, days, syms, snaps):
    """Classify every stock on every history day. Adds snaps[t]["g"] = [[j, code, days, gap x1000], ...]
    for stocks shown that day, and returns (latest codes by symbol, review stats)."""
    day64 = np.array(days, dtype="datetime64[D]")
    T, N = len(days), len(syms)
    shown = np.zeros((T, N), bool)
    for t, x in enumerate(snaps):
        shown[t, x["i"]] = True
    ever = np.flatnonzero(shown.any(0))
    per_stock = {}
    g = [[] for _ in range(T)]
    for j in ever:
        pr = prices.get(syms[j])
        if not pr:
            continue
        code, d, gap = classify(pr["open"], pr["high"], pr["low"], pr["close"], pr["volume"])
        d64 = np.array(pr["dates"], dtype="datetime64[D]")
        k = np.searchsorted(d64, day64)
        kc = np.clip(k, 0, len(d64) - 1)
        ok = (k < len(d64)) & (d64[kc] == day64) & shown[:, j]     # traded that exact day and shown
        per_stock[j] = (kc, ok, code, d, gap, np.asarray(pr["close"], float))
        for t in np.flatnonzero(ok & (code[kc] > 0)):
            b = kc[t]
            dd = d[b]
            g[t].append([int(j), int(code[b]), int(np.ceil(dd)) if np.isfinite(dd) else 99, int(round(float(gap[b]) * 1000))])
    for t in range(T):
        snaps[t]["g"] = g[t]
    latest = {syms[j]: (cd, dd, gp) for j, cd, dd, gp in (g[-1] if T else [])}
    return latest, review_stats(per_stock, T)


def review_stats(per_stock, T, look=500):
    """How well the watch lists predicted signals over the last `look` days (shown stocks only)."""
    t0 = max(0, T - look)
    n5 = h5 = n15 = h15 = base_n = base_h = 0
    sig_n = sig_in5 = sig_in15 = 0
    fwd = {10: [], 20: [], 40: []}
    per_day = np.zeros(T, int)
    for j, (kc, ok, code, d, gap, close) in per_stock.items():
        nb = len(code)
        sig_idx = np.flatnonzero(code == SIGNAL)
        ts = np.flatnonzero(ok[t0:]) + t0
        b = kc[ts]
        keep = b + 15 < nb
        ts, b = ts[keep], b[keep]
        if not len(b):
            continue
        cd = code[b]
        pos = np.searchsorted(sig_idx, b, side="right")
        nxt = np.where(pos < len(sig_idx), sig_idx[np.clip(pos, 0, max(len(sig_idx) - 1, 0))] if len(sig_idx) else 0, 10 ** 9) - b
        if not len(sig_idx):
            nxt = np.full(len(b), 10 ** 9)
        per_day[ts[cd == SIGNAL]] += 1
        n5 += int((cd == D5).sum()); h5 += int(((cd == D5) & (nxt <= 5)).sum())
        n15 += int((cd == D15).sum()); h15 += int(((cd == D15) & (nxt <= 15)).sum())
        base_n += len(b); base_h += int((nxt <= 5).sum())
        for bb in b[cd == SIGNAL]:
            if bb < 15 or bb + 40 >= nb:
                continue
            sig_n += 1
            sig_in5 += bool((code[bb - 5:bb] == D5).any())
            sig_in15 += bool(np.isin(code[bb - 15:bb], [D5, D15]).any())
            for n in fwd:
                fwd[n].append(close[bb + n] / close[bb] - 1)
    q = lambda a, x: round(float(np.percentile(a, x)) * 100, 1) if a else None
    last = per_day[t0:]
    return {
        "days": T - t0,
        "list5": {"stock_days": n5, "signal_within_5": round(h5 / n5, 3) if n5 else None},
        "list15": {"stock_days": n15, "signal_within_15": round(h15 / n15, 3) if n15 else None},
        "base_rate_5": round(base_h / base_n, 3) if base_n else None,
        "signals": sig_n,
        "signals_flagged_5d_before": round(sig_in5 / sig_n, 3) if sig_n else None,
        "signals_flagged_15d_before": round(sig_in15 / sig_n, 3) if sig_n else None,
        "signals_per_day": {"mean": round(float(last.mean()), 2) if len(last) else None,
                            "median": float(np.median(last)) if len(last) else None,
                            "max": int(last.max()) if len(last) else None},
        "after_signal_pct": {f"{n}d": {"median": q(v, 50), "p25": q(v, 25), "p75": q(v, 75),
                                       "up": round(float(np.mean(np.array(v) > 0)), 3) if v else None}
                             for n, v in fwd.items()},
    }
