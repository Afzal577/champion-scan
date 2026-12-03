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
    nearhi_w=-0.25,  # watch lists: within 25% of the 60-bar high (they are mid-pullback)
    adr=0.015,       # not pinned: average daily range of the last 10 bars at least 1.5% ...
    crng=0.03,       # ... and closes over the last 20 bars spread at least 3% (rules out takeover targets)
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
            "need": np.maximum(_roll(c, 5, np.max) / c, 1.03) - 1,   # rise needed tomorrow for a buy candle
            "rng5": _roll(h, 5, np.max) / _roll(l, 5, np.min) - 1,
            "vdry": _sma(v, 5) / _sma(v, 20),
            "paused": c / _roll(c, 10, np.max) - 1,
            "adr10": _shift(_sma((h - l) / c, 10)),
            "crng20": _shift(_roll(c, 20, np.max) / _roll(c, 20, np.min) - 1),
            "tight15": _shift(_roll(c, 15, np.max) / _roll(c, 15, np.min) - 1),   # closes of the 15 bars before
            "ext20": c / s20 - 1,
            "slope20": s30 / _shift(s30, 20) - 1,
            "hi52": c / _roll(h, 252, np.max) - 1,
            "up52": c / _roll(l, 252, np.min) - 1,
            "s200": c / _sma(c, 200) - 1,
            "hi20": c / _shift(_roll(h, 20, np.max)) - 1,
        }
        f["tightN"] = f["tight15"] / f["adr10"]    # base tightness in units of the stock's own daily range
        f["extN"] = f["ext20"] / f["adr10"]        # distance above the SMA 20, same units
    return f


def _ok(x):
    return np.nan_to_num(x, nan=0).astype(bool)


def trend_ok(f, p=P):
    with np.errstate(invalid="ignore"):
        return _ok((f["ribbon"] >= p["ribbon"]) & (f["s30slope"] >= p["slope"]) & (f["above10"] >= p["above"])
                   & (f["adv"] >= p["adv"]) & (f["nearhi"] >= p["nearhi"]) & (f["adr10"] >= p["adr"]) & (f["crng20"] >= p["crng"]))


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


def classify(o, h, l, c, v, p=P, f=None):
    """Returns (code, days, gap) per bar: code 1 signal, 2 within 5 days, 3 within 15 days, 0 none.
    5 days: trend in place, price paused (today below its best close of the last 10 days), the last 3 lows
    within 4% of the SMA 20, and a buy candle is within reach (needs no more than a 6% rise).
    15 days: trend in place, paused, lows 4-15% above the SMA 20, and the rising SMA 20 gets there within 15 days."""
    if f is None:
        f = features(o, h, l, c, v)
    sig = signals(f, p)
    d = eta(f, p)
    with np.errstate(invalid="ignore"):
        base = trend_ok(f, dict(p, nearhi=p["nearhi_w"])) & _ok(f["hold"] >= p["hold"]) & _ok(f["paused"] <= -0.01) & ~sig
        on = _ok(f["gap3"] <= p["touch"])
        w5 = base & on & _ok(f["need"] <= 0.06)
        w15 = base & ~on & _ok(f["gap3"] <= 0.15) & (d <= 15)
    code = np.zeros(len(c), np.int8)
    code[w15] = D15
    code[w5] = D5
    code[sig] = SIGNAL
    return code, d, f["gap3"]


# ---------------------------------------------------------------- review sheet (Afzal marks ★ / ✕)
SIGFEAT = []      # trait values of every signal in CANDIDATES (for testing rule changes against feedback)
TEST_KEYS = ("tight15", "crng20", "ext20", "slope20", "adv", "up52", "s200", "hi52", "hi20", "vol20", "chg", "tightN", "extN", "adr10")
CANDIDATES = []   # filled by run(): (symbol, day, "signal" | "near:<rule>") for stocks shown that day
SIGF = {}         # (symbol, day) -> trait values of that signal
SIGOUT = {}       # (symbol, day) -> what happened after each signal (filled by run())
BASEOUT = []      # the same for every 10th day of every stock on the list (the "any stock, any day" baseline)
FWD = 60          # trading days of outcome needed


def outcome(o, h, l, c, s20, b):
    """What happened after buying on the close of bar b. Ratios only. None when 60 bars of future are missing."""
    if b + FWD >= len(c) or not np.isfinite(c[b]) or c[b] <= 0:
        return None
    r = {f"r{n}": c[b + n] / c[b] - 1 for n in (10, 20, 60)}
    r["mfe60"] = np.max(h[b + 1:b + FWD + 1]) / c[b] - 1             # best high within 60 days
    r["stop20"] = float(np.min(l[b + 1:b + 21]) < l[b])               # signal-day low broken within 20 days
    x = b + FWD                                                       # simple exit: first close below the SMA 20
    for i in range(b + 1, b + FWD + 1):
        if np.isfinite(s20[i]) and c[i] < s20[i]:
            x = i; break
    r["trade"] = c[x] / c[b] - 1
    r["held"] = x - b
    return r

# each rule: (name, feature, pass test, "near" test). A near-miss passes every rule or is near on it,
# and fails exactly one. Pinned stocks (takeover targets) are never near-misses.
NEAR_RULES = [
    ("chg", "chg", lambda x: x >= P["chg"], lambda x: x >= 0.02),
    ("cpos", "cpos", lambda x: x >= P["cpos"], lambda x: x >= 0.50),
    ("body", "body", lambda x: x >= P["body"], lambda x: x >= 0.35),
    ("brk5c", "brk5c", lambda x: x > 0, lambda x: x > -0.01),
    ("touch", "touch20", lambda x: x <= P["touch"], lambda x: x <= 0.08),
    ("under", "touch30", lambda x: x >= P["under"], lambda x: x >= -0.12),
    ("vol", "vol20", lambda x: x >= P["vol"], lambda x: x >= 0.60),
    ("pause", "pause", lambda x: x <= P["pause"], lambda x: x == x),
    ("ribbon", "ribbon", lambda x: x >= P["ribbon"], lambda x: x >= -0.02),
    ("slope", "s30slope", lambda x: x >= P["slope"], lambda x: x >= 0.0),
    ("above", "above10", lambda x: x >= P["above"], lambda x: x >= 6),
    ("adv", "adv", lambda x: x >= P["adv"], lambda x: x >= 0.25),
    ("nearhi", "nearhi", lambda x: x >= P["nearhi"], lambda x: x >= -0.25),
]


def near_miss(f):
    """Per bar: the one rule a near-miss fails ("" if not a near-miss)."""
    n = len(f["chg"])
    fails = np.zeros(n, int)
    which = np.full(n, "", dtype=object)
    ok = _ok(f["adr10"] >= P["adr"]) & _ok(f["crng20"] >= P["crng"])
    with np.errstate(invalid="ignore"):
        for name, key, passes, near in NEAR_RULES:
            x = f[key]
            ps = _ok(passes(x))
            ok &= ps | _ok(near(x))
            which[~ps] = name
            fails += ~ps
    out = np.full(n, "", dtype=object)
    sel = ok & (fails == 1)
    out[sel] = which[sel]
    return out


def review_sample(days, n=150, recent_days=21, n_recent=25, n_near=30, seed=20261203):
    """150 setups in random order: recent signals, older signals spread over the years, and near-misses
    (one rule short). At most 2 per stock. Uses CANDIDATES from run()."""
    rng = np.random.default_rng(seed)
    cutoff = days[-recent_days] if len(days) >= recent_days else days[0]
    sig = [c for c in CANDIDATES if c[2] == "signal"]
    near = [c for c in CANDIDATES if c[2] != "signal"]
    per = {}
    out = []

    def take(pool, k):
        pool = [pool[i] for i in rng.permutation(len(pool))]
        got = 0
        for c in pool:
            if got >= k:
                break
            if per.get(c[0], 0) >= 2 or c in out:
                continue
            per[c[0]] = per.get(c[0], 0) + 1
            out.append(c); got += 1
    take([c for c in sig if c[1] >= cutoff], n_recent)
    # near-misses: round-robin over the rule they fail, so each rule is represented
    by_rule = {}
    for c in near:
        by_rule.setdefault(c[2], []).append(c)
    rules = sorted(by_rule)
    for i in range(n_near):
        if not rules:
            break
        take(by_rule[rules[i % len(rules)]], 1)
    take([c for c in sig if c[1] < cutoff], n - len(out))
    return [out[i] for i in rng.permutation(len(out))]


def edge_sample(days, n=300, fwd=60, gap=20, seed=20261203):
    """Edge test sheet: n signals drawn uniformly at random from every signal the scan found, oldest history day
    onwards, leaving out the last `fwd` trading days so every chart has a known outcome. Two picks of the same
    stock are at least `gap` trading days apart, so the sheet holds no near-identical charts."""
    rng = np.random.default_rng(seed)
    if len(days) <= fwd:
        return []
    last = days[-fwd - 1]
    pos = {d: i for i, d in enumerate(days)}
    pool = [c for c in CANDIDATES if c[2] == "signal" and c[1] <= last]
    out, taken = [], {}
    for i in rng.permutation(len(pool)):
        c = pool[i]
        t = pos.get(c[1])
        if t is None or any(abs(t - u) < gap for u in taken.get(c[0], ())):
            continue
        taken.setdefault(c[0], []).append(t)
        out.append(c)
        if len(out) >= n:
            break
    return out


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
    CANDIDATES.clear(); SIGFEAT.clear(); SIGF.clear(); SIGOUT.clear(); BASEOUT.clear()
    g = [[] for _ in range(T)]
    for j in ever:
        pr = prices.get(syms[j])
        if not pr:
            continue
        f = features(pr["open"], pr["high"], pr["low"], pr["close"], pr["volume"])
        code, d, gap = classify(pr["open"], pr["high"], pr["low"], pr["close"], pr["volume"], f=f)
        d64 = np.array(pr["dates"], dtype="datetime64[D]")
        k = np.searchsorted(d64, day64)
        kc = np.clip(k, 0, len(d64) - 1)
        ok = (k < len(d64)) & (d64[kc] == day64) & shown[:, j]     # traded that exact day and shown
        per_stock[j] = (kc, ok, code, d, gap, np.asarray(pr["close"], float))
        nm_rule = near_miss(f)
        oa, ha, la, ca = (np.asarray(pr[k], float) for k in ("open", "high", "low", "close"))
        for t in np.flatnonzero(ok)[int(j) % 10::10]:
            x = outcome(oa, ha, la, ca, f["s20"], kc[t])
            if x:
                BASEOUT.append(x)
        for t in np.flatnonzero(ok):
            b = kc[t]
            if code[b] == SIGNAL:
                x = outcome(oa, ha, la, ca, f["s20"], b)
                if x:
                    SIGOUT[(syms[j], days[t])] = x
                CANDIDATES.append((syms[j], days[t], "signal"))
                SIGFEAT.append({k: float(f[k][b]) for k in TEST_KEYS})
                SIGF[(syms[j], days[t])] = SIGFEAT[-1]
            elif nm_rule[b]:
                CANDIDATES.append((syms[j], days[t], "near:" + nm_rule[b]))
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


EXAMPLES = {"us": [("ASTS", "2024-07-12"), ("ONDS", "2025-07-10"), ("WYNN", "2025-08-12"), ("DELL", "2026-04-16")],
            "in": [("BSOFT", "2023-07-13"), ("HINDCOPPER", "2025-12-12"), ("HINDCOPPER", "2025-12-18")]}


def _watch_variants(f, sig, p, rs):
    base = trend_ok(f, dict(p, nearhi=p["nearhi_w"])) & _ok(f["hold"] >= p["hold"]) & ~sig
    d = eta(f, p)
    with np.errstate(invalid="ignore"):
        paused = _ok(f["paused"] <= -0.01)
        reach = _ok(f["need"] <= 0.06)
        on = _ok(f["gap3"] <= p["touch"])
        near2 = _ok(f["gap3"] <= 0.02)
        tight = _ok(f["rng5"] <= 0.10)
        appr = ~on & (d <= 15) & _ok(f["gap3"] <= 0.15)
    r80, r90 = rs >= 80, rs >= 90
    A = base & paused & reach & on
    F = base & paused & appr
    return {
        "A on+paused+reach": (A, F),
        "B A+RS80": (A & r80, F & r80),
        "C A+RS90": (A & r90, F & r90),
        "D near2+RS80": (base & paused & reach & near2 & r80, base & paused & ~near2 & (d <= 15) & r80),
        "E A+tight+RS80": (A & tight & r80, F & r80),
    }


def evaluate_variants(prices, days, syms, snaps, log, market="us", look=500):
    """Logs, per variant, signals per day, 20-day result after signals, and watch-list size / hit rate / recall.
    Aggregates only: no prices or values reach the log."""
    T = len(days)
    t0 = max(0, T - look)
    day64 = np.array(days, dtype="datetime64[D]")
    N = len(syms)
    shown = np.zeros((T, N), bool)
    R = np.zeros((T, N), np.int16)
    for t, x in enumerate(snaps):
        shown[t, x["i"]] = True
        R[t, x["i"]] = x["a"]
    stocks = []
    for j in np.flatnonzero(shown.any(0)):
        pr = prices.get(syms[j])
        if not pr or len(pr["close"]) < 160:
            continue
        d64 = np.array(pr["dates"], dtype="datetime64[D]")
        k = np.searchsorted(d64, day64)
        kc = np.clip(k, 0, len(d64) - 1)
        ok = (k < len(d64)) & (d64[kc] == day64) & shown[:, j]
        elig = np.zeros(len(d64), bool)
        tt = np.flatnonzero(ok[t0:]) + t0
        elig[kc[tt]] = True
        rs = np.zeros(len(d64), np.int16)
        ta = np.flatnonzero(ok)
        rs[kc[ta]] = R[ta, j]
        stocks.append((syms[j], pr, features(pr["open"], pr["high"], pr["low"], pr["close"], pr["volume"]), elig, rs))
    log(f"Setup evaluation: {len(stocks)} stocks, last {T - t0} days")
    # signal variants
    sig_vars = {"S0 base": (dict(P), 0), "S5 RS80": (dict(P), 80), "S6 RS90": (dict(P), 90), "S7 vol1.2+RS80": (dict(P, vol=1.2), 80)}
    for name, (p, rmin) in sig_vars.items():
        n = 0; fwd = []
        for sym, pr, f, elig, rs in stocks:
            sig = signals(f, p) & elig & (rs >= rmin)
            c = np.asarray(pr["close"], float)
            for b in np.flatnonzero(sig):
                n += 1
                if b + 20 < len(c):
                    fwd.append(c[b + 20] / c[b] - 1)
        fw = np.array(fwd)
        log(f"  {name}: {n / (T - t0):.1f} signals a day; 20 days later median {np.median(fw) * 100:+.1f}%, "
            f"up {np.mean(fw > 0) * 100:.0f}%, avg {np.mean(fw) * 100:+.1f}%" if len(fw) else f"  {name}: no signals")
    # all stocks' 20-day results as a yardstick
    allf = []
    for sym, pr, f, elig, rs in stocks:
        c = np.asarray(pr["close"], float); b = np.flatnonzero(elig); b = b[b + 20 < len(c)]
        allf.append(c[b + 20] / c[b] - 1)
    allf = np.concatenate(allf) if allf else np.array([])
    if len(allf):
        log(f"  any shown stock, any day: 20 days later median {np.median(allf) * 100:+.1f}%, up {np.mean(allf > 0) * 100:.0f}%, avg {np.mean(allf) * 100:+.1f}%")
    # examples
    bysym = {s: (pr, f) for s, pr, f, e, r in stocks}
    for sym, day in EXAMPLES.get(market, []):
        if sym not in bysym:
            log(f"  example {sym} {day}: not in the shown list"); continue
        pr, f = bysym[sym]
        if day not in pr["dates"]:
            log(f"  example {sym} {day}: no bar"); continue
        b = pr["dates"].index(day)
        log(f"  example {sym} {day}: " + ", ".join(f"{name.split()[0]} {'yes' if signals(f, p)[b] else 'no'}" for name, (p, rmin) in sig_vars.items()))
    # watch variants (signals = base)
    acc = {}
    for sym, pr, f, elig, rs in stocks:
        sig = signals(f, P)
        nb = len(sig)
        sidx = np.flatnonzero(sig)
        b = np.flatnonzero(elig); b = b[b + 15 < nb]
        if not len(b):
            continue
        pos = np.searchsorted(sidx, b, side="right")
        nxt = (sidx[np.minimum(pos, len(sidx) - 1)] - b) if len(sidx) else np.full(len(b), 10 ** 9)
        nxt = np.where(pos < len(sidx), nxt, 10 ** 9)
        sig_b = sidx[elig[sidx] & (sidx >= 15) & (sidx + 15 < nb)]
        for name, (in5, in15) in _watch_variants(f, sig, P, rs).items():
            a = acc.setdefault(name, [0, 0, 0, 0, 0, 0, 0, 0, 0])
            a[0] += int(in5[b].sum()); a[1] += int((in5[b] & (nxt <= 5)).sum())
            a[2] += int(in15[b].sum()); a[3] += int((in15[b] & (nxt <= 15)).sum())
            a[4] += len(sig_b)
            a[5] += sum(bool(in5[x - 5:x].any()) for x in sig_b)
            a[6] += sum(bool((in5[x - 15:x] | in15[x - 15:x]).any()) for x in sig_b)
            a[7] += int((nxt <= 5).sum()); a[8] += len(b)
    for name, a in acc.items():
        nd = T - t0
        log(f"  {name}: 5-day list {a[0] / nd:.0f}/day, hit {a[1] / max(a[0], 1) * 100:.1f}%, catches {a[5] / max(a[4], 1) * 100:.0f}% of signals | "
            f"15-day list {a[2] / nd:.0f}/day, hit {a[3] / max(a[2], 1) * 100:.1f}%, either list catches {a[6] / max(a[4], 1) * 100:.0f}%")
    if acc:
        a = next(iter(acc.values()))
        log(f"  base rate: a shown stock signals within 5 days on {a[7] / max(a[8], 1) * 100:.1f}% of days")


def _summ(rows):
    if not rows:
        return "none"
    a = lambda k: np.array([r[k] for r in rows], float)
    pc = lambda x: f"{x * 100:+.1f}%"
    t = a("trade")
    win, loss = t[t > 0], t[t <= 0]
    pf = win.sum() / -loss.sum() if loss.sum() < 0 else float("inf")
    return (f"n {len(rows)} | 20d avg {pc(a('r20').mean())} med {pc(np.median(a('r20')))} up {np.mean(a('r20') > 0) * 100:.0f}% | "
            f"60d avg {pc(a('r60').mean())} med {pc(np.median(a('r60')))} | best high in 60d med {pc(np.median(a('mfe60')))} | "
            f"signal low broken in 20d {a('stop20').mean() * 100:.0f}% | SMA20-exit trade avg {pc(t.mean())} win {np.mean(t > 0) * 100:.0f}% "
            f"avg win {pc(win.mean()) if len(win) else '-'} avg loss {pc(loss.mean()) if len(loss) else '-'} PF {pf:.2f} held med {np.median(a('held')):.0f}d")


def edge_report(review, fb, log):
    """The edge test: every signal vs any stock on any day, and the A+ charts vs the rest of the sheet he saw."""
    log(f"Edge {review['id']}: all signals   {_summ(list(SIGOUT.values()))}")
    log(f"Edge {review['id']}: any stock/day {_summ(BASEOUT)}")
    if fb is None:
        return
    ap = {(x["s"], x["d"]) for x in fb.get("marked", []) if x.get("m") in ("A+", "star", 1)}
    seen = int(fb.get("seen") or len(review["items"]))
    items = [tuple(x[:2]) for x in review["items"][:seen]]
    a = [SIGOUT[k] for k in items if k in ap and k in SIGOUT]
    r = [SIGOUT[k] for k in items if k not in ap and k in SIGOUT]
    log(f"Edge {review['id']}: A+ {len(ap)} of {seen} seen")
    log(f"Edge {review['id']}: A+            {_summ(a)}")
    log(f"Edge {review['id']}: not A+        {_summ(r)}")
    for k in sorted(ap):
        log(f"  A+: {k[0]} {k[1]}")
    fa = [SIGF[k] for k in items if k in ap and k in SIGF]
    fr = [SIGF[k] for k in items if k not in ap and k in SIGF]
    if fa and fr:
        for key in TEST_KEYS:
            va = np.array([x[key] for x in fa], float); vr = np.array([x[key] for x in fr], float)
            va, vr = va[np.isfinite(va)], vr[np.isfinite(vr)]
            if len(va) and len(vr):
                log(f"  trait {key}: A+ median {np.median(va):.3f} (range {va.min():.3f} to {va.max():.3f}) | rest median {np.median(vr):.3f} "
                    f"(p25 {np.percentile(vr, 25):.3f}, p75 {np.percentile(vr, 75):.3f})")


def feedback_report(prices, review, fb, log):
    """Compare charts Afzal rejected (✕) with the ones he starred or left blank. Logs medians of each trait
    (ratios only, no prices) and the symbols / dates of the charts not rejected."""
    marks = {(x["s"], x["d"]): x["m"] for x in fb.get("marked", [])}
    rows = []
    for sym, day, kind in review["items"]:
        pr = prices.get(sym)
        if not pr or day not in pr["dates"]:
            continue
        b = pr["dates"].index(day)
        o, h, l, c, v = (np.asarray(pr[k], float) for k in ("open", "high", "low", "close", "volume"))
        f = features(o, h, l, c, v)
        with np.errstate(divide="ignore", invalid="ignore"):
            hi52 = c[b] / np.max(h[max(0, b - 251):b + 1]) - 1
            lo52 = c[b] / np.min(l[max(0, b - 251):b + 1]) - 1
            hi20 = c[b] / np.max(h[max(0, b - 20):b]) - 1
            ext = {
                "hi52": hi52, "up52": lo52, "hi20": hi20,
                "tight15": np.max(c[max(0, b - 15):b]) / np.min(c[max(0, b - 15):b]) - 1,
                "slope20": f["s30"][b] / f["s30"][b - 20] - 1 if b >= 50 else np.nan,
                "ext20": c[b] / f["s20"][b] - 1,
                "days_hi": b - (max(0, b - 59) + int(np.argmax(h[max(0, b - 59):b + 1]))),
                "s200": c[b] / np.mean(c[max(0, b - 199):b + 1]) - 1,
            }
        row = {k: float(f[k][b]) for k in ("chg", "cpos", "body", "touch20", "touch30", "vol20", "ribbon", "s30slope",
                                          "above10", "adv", "nearhi", "adr10", "crng20", "pause", "tightN", "extN")}
        row.update({k: float(x) for k, x in ext.items()})
        row["_m"] = marks.get((sym, day), "blank")
        row["_k"] = kind
        row["_s"] = f"{sym} {day} {kind}"
        rows.append(row)
    groups = {g: [r for r in rows if r["_m"] == g] for g in ("star", "blank", "x")}
    log(f"Feedback {review['id']}: " + ", ".join(f"{g} {len(v)}" for g, v in groups.items())
        + f"; signals rejected {sum(1 for r in groups['x'] if r['_k'] == 'signal')} of {sum(1 for r in rows if r['_k'] == 'signal')}, "
        f"near-misses rejected {sum(1 for r in groups['x'] if r['_k'] != 'signal')} of {sum(1 for r in rows if r['_k'] != 'signal')}")
    keys = [k for k in rows[0] if not k.startswith("_")] if rows else []
    for k in keys:
        parts = []
        for g, v in groups.items():
            a = np.array([r[k] for r in v if np.isfinite(r[k])])
            if len(a):
                parts.append(f"{g} median {np.median(a):.3f} (p25 {np.percentile(a, 25):.3f}, p75 {np.percentile(a, 75):.3f})")
        log(f"  {k}: " + " | ".join(parts))
    for r in groups["star"] + groups["blank"]:
        log(f"  kept: {r['_s']} ({r['_m']})")
    # candidate extra rules: how many kept / rejected charts pass, and how many signals a day remain
    tests = {
        "tight15<=0.10": lambda r: r["tight15"] <= 0.10,
        "tight15<=0.12": lambda r: r["tight15"] <= 0.12,
        "crng20<=0.14": lambda r: r["crng20"] <= 0.14,
        "ext20<=0.08": lambda r: r["ext20"] <= 0.08,
        "slope20>=0.10": lambda r: r["slope20"] >= 0.10,
        "adv>=0.60": lambda r: r["adv"] >= 0.60,
        "s200>=0.25": lambda r: r["s200"] >= 0.25,
        "hi52>=-0.10": lambda r: r["hi52"] >= -0.10,
        "hi20<=0.01": lambda r: r["hi20"] <= 0.01,
        "tightN<=2.5": lambda r: r["tightN"] <= 2.5,
        "tightN<=3.0": lambda r: r["tightN"] <= 3.0,
        "extN<=2.0": lambda r: r["extN"] <= 2.0,
        "F tightN<=2.5 & extN<=2.0": lambda r: r["tightN"] <= 2.5 and r["extN"] <= 2.0,
        "G F & slope20>=0.10": lambda r: r["tightN"] <= 2.5 and r["extN"] <= 2.0 and r["slope20"] >= 0.10,
        "H tightN<=3 & slope20>=0.10 & s200>=0.25": lambda r: r["tightN"] <= 3.0 and r["slope20"] >= 0.10 and r["s200"] >= 0.25,
        "hi52>=-0.05": lambda r: r["hi52"] >= -0.05,
        "up52>=0.80": lambda r: r["up52"] >= 0.80,
        "s200>=0.30": lambda r: r["s200"] >= 0.30,
        "J hi52>=-0.05 & s200>=0.30": lambda r: r["hi52"] >= -0.05 and r["s200"] >= 0.30,
        "K J & up52>=0.80": lambda r: r["hi52"] >= -0.05 and r["s200"] >= 0.30 and r["up52"] >= 0.80,
        "L hi52>=-0.10 & s200>=0.35 & up52>=0.80": lambda r: r["hi52"] >= -0.10 and r["s200"] >= 0.35 and r["up52"] >= 0.80,
        "M K & slope20>=0.10": lambda r: r["hi52"] >= -0.05 and r["s200"] >= 0.30 and r["up52"] >= 0.80 and r["slope20"] >= 0.10,
        "A tight15<=0.12 & ext20<=0.08": lambda r: r["tight15"] <= 0.12 and r["ext20"] <= 0.08,
        "B A & slope20>=0.10": lambda r: r["tight15"] <= 0.12 and r["ext20"] <= 0.08 and r["slope20"] >= 0.10,
        "C B & s200>=0.25": lambda r: r["tight15"] <= 0.12 and r["ext20"] <= 0.08 and r["slope20"] >= 0.10 and r["s200"] >= 0.25,
        "D tight15<=0.10 & slope20>=0.10 & hi52>=-0.10": lambda r: r["tight15"] <= 0.10 and r["slope20"] >= 0.10 and r["hi52"] >= -0.10,
        "E crng20<=0.14 & ext20<=0.08 & adv>=0.60": lambda r: r["crng20"] <= 0.14 and r["ext20"] <= 0.08 and r["adv"] >= 0.60,
    }
    ndays = len({c[1] for c in CANDIDATES if c[2] == "signal"}) or 1
    for name, fn in tests.items():
        safe = lambda r: bool(fn(r)) if all(np.isfinite(r.get(k, np.nan)) for k in TEST_KEYS if k in r) else False
        kp = sum(1 for r in groups["star"] + groups["blank"] if safe(r))
        rj = sum(1 for r in groups["x"] if safe(r) and r["_k"] == "signal")
        nrj = sum(1 for r in groups["x"] if r["_k"] == "signal")
        left = sum(1 for x in SIGFEAT if safe(x))
        log(f"  test {name}: kept {kp}/{len(groups['star']) + len(groups['blank'])} pass, rejected signals {rj}/{nrj} pass, "
            f"signals kept {left}/{len(SIGFEAT)} ({left / max(len(SIGFEAT), 1) * 100:.0f}%)")
