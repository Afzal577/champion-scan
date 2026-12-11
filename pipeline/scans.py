"""Scans (his ask, 5 Dec 2026). Each scan flags stocks on daily candles, for the latest day and every history day.

Big Gainers (bo, history k) = his MarketInOut breakout scan:
    (cvol > avol(20) * 1.5 or cvol > avol(100) * 1.5 or cvol > avol(5) * 1.5)
    and (atr(1) > atr(20) * 1.5 or atr(1) > atr(100) * 1.5 or atr(1) > atr(5) * 1.5)
    and price > close[1]
    (the "price > sma(150)" condition was removed at his request, 9 Dec 2026; a stock now needs only 6 candles,
    so new listings can show up.)
Big Losers (bd, history kd) = the same volume and range conditions with price < close[1]; no SMA condition
    (his call, 5 Dec 2026). Still needs 151 candles, as before.
avol(n) and atr(n) are simple averages over the last n days including today; atr(1) is today's true range.
Big Gainers Weekly (bgw, history kgw; his ask, 11 Dec 2026) = the Big Gainers conditions on weekly candles (avol /
    atr over the last n weeks, close[1] = last week's close). Each day uses its week so far (Monday to that day), as
    it would have looked live: the latest day shows the current, unfinished week; a past Friday shows that full week.
    Weekly candles are built from the daily prices (2021 on), so the 100-week averages exist; needs 6 weeks.
"""
import numpy as np


def _sma(a, n):
    out = np.full(len(a), np.nan)
    if len(a) >= n:
        c = np.concatenate([[0.0], np.cumsum(a)])
        out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def breakout(h, l, c, v, down=False):
    h, l, c, v = (np.asarray(x, float) for x in (h, l, c, v))
    n = len(c)
    if n < 2:
        return np.zeros(n, bool)
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    tr[0] = h[0] - l[0]
    with np.errstate(invalid="ignore"):
        vol = np.zeros(n, bool)
        rng = np.zeros(n, bool)
        for k in (5, 20, 100):
            vol |= v > 1.5 * _sma(v, k)
            rng |= tr > 1.5 * _sma(tr, k)
        move = c < pc if down else c > pc
    return vol & rng & move


def breakout_weekly(dates, h, l, c, v):
    """Per daily candle: does the week so far (its Monday up to this day) pass the Big Gainers conditions on
    weekly candles? Earlier weeks are complete weekly candles."""
    h, l, c, v = (np.asarray(x, float) for x in (h, l, c, v))
    n = len(c)
    out = np.zeros(n, bool)
    if n < 2:
        return out
    d = np.array(dates, dtype="datetime64[D]").astype(np.int64)
    wk = (d + 3) // 7                                   # Monday-based weeks
    st = np.flatnonzero(np.r_[True, wk[1:] != wk[:-1]])
    en = np.r_[st[1:], n]
    nw = len(st)
    # complete weekly candles
    W_h = np.maximum.reduceat(h, st)
    W_l = np.minimum.reduceat(l, st)
    W_c = c[en - 1]
    W_v = np.add.reduceat(v, st)
    W_pc = np.r_[np.nan, W_c[:-1]]
    W_tr = np.fmax(W_h - W_l, np.fmax(np.abs(W_h - W_pc), np.abs(W_l - W_pc)))
    W_tr[0] = W_h[0] - W_l[0]
    cv = np.r_[0.0, np.cumsum(W_v)]
    ct = np.r_[0.0, np.cumsum(W_tr)]
    with np.errstate(invalid="ignore"):
        for q in range(1, nw):
            if q + 1 < MIN_WEEKS:
                continue
            a, b = st[q], en[q]
            ph = np.maximum.accumulate(h[a:b])
            pl = np.minimum.accumulate(l[a:b])
            pv = np.cumsum(v[a:b])
            pc = W_c[q - 1]
            tr = np.fmax(ph, pc) - np.fmin(pl, pc)
            vol = np.zeros(b - a, bool)
            rng = np.zeros(b - a, bool)
            for k in (5, 20, 100):
                if q + 1 < k:
                    continue
                sv = (cv[q] - cv[q - k + 1] + pv) / k     # the last k-1 complete weeks plus this week so far
                stt = (ct[q] - ct[q - k + 1] + tr) / k
                vol |= pv > 1.5 * sv
                rng |= tr > 1.5 * stt
            out[a:b] = vol & rng & (c[a:b] > pc)
    return out


MIN_WEEKS = 6
SCANS = (("bo", "k", False), ("bd", "kd", True), ("bgw", "kgw", "w"))   # (row field, history field, down / "w" weekly)
MIN_BARS = {"bo": 6, "bd": 151, "bgw": 6}   # candles a stock needs for each scan (Big Gainers lowered from 151 on 9 Dec 2026)


def apply(prices, rows, days, hsyms, snaps, latest):
    """Sets r["bo"] / r["bd"] / r["bgw"] = 1 on today's rows that pass, and x["k"] / x["kd"] / x["kgw"] (stock indices)
    on each history day.
    Returns {field: (today's count, history days with at least one)}."""
    flags = {}

    def get(sym):
        if sym not in flags:
            pr = prices.get(sym)
            if not pr or len(pr["close"]) < min(MIN_BARS.values()):
                flags[sym] = None
            else:
                args = (pr["high"], pr["low"], pr["close"], pr["volume"])
                n = len(pr["close"])
                flags[sym] = (np.array(pr["dates"], dtype="datetime64[D]"),
                              {f: (breakout_weekly(pr["dates"], *args) if dn == "w" else breakout(*args, down=dn))
                               if n >= MIN_BARS[f] else np.zeros(n, bool)
                               for f, _, dn in SCANS})
        return flags[sym]

    d_last = np.datetime64(latest)
    out = {}
    for f, hk, _ in SCANS:
        n_today = 0
        for r in rows:
            g = get(r["s"])
            if g is None:
                continue
            i = int(np.searchsorted(g[0], d_last, side="right")) - 1
            if i >= 0 and g[0][i] == d_last and g[1][f][i]:
                r[f] = 1
                n_today += 1
        n_days = 0
        if days and snaps:
            dd = np.array(days, dtype="datetime64[D]")
            M = np.zeros((len(days), len(hsyms)), bool)
            for j, sym in enumerate(hsyms):
                g = get(sym)
                if g is None:
                    continue
                pos = np.searchsorted(dd, g[0])
                ok = (pos < len(dd)) & g[1][f]
                ok[ok] &= dd[pos[ok]] == g[0][ok]
                M[pos[ok], j] = True
            for t, x in enumerate(snaps):
                ix = np.asarray(x["i"])
                x[hk] = ix[M[t, ix]] if len(ix) else ix
                n_days += bool(len(x[hk]))
        out[f] = (n_today, n_days)
    return out
