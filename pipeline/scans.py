"""Scans (his ask, 5 Dec 2026). Each scan flags stocks on daily candles, for the latest day and every history day.

Big Gainers (bo, history k) = his MarketInOut breakout scan:
    (cvol > avol(20) * 1.5 or cvol > avol(100) * 1.5 or cvol > avol(5) * 1.5)
    and (atr(1) > atr(20) * 1.5 or atr(1) > atr(100) * 1.5 or atr(1) > atr(5) * 1.5)
    and price > close[1] and price > sma(150)
Big Losers (bd, history kd) = the same volume and range conditions with price < close[1]; no SMA 150 condition
    (his call, 5 Dec 2026: not relevant for the losers).
avol(n) and atr(n) are simple averages over the last n days including today; atr(1) is today's true range.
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
        if down:
            move, side = c < pc, True
        else:
            move, side = c > pc, c > _sma(c, 150)
    return vol & rng & move & side


SCANS = (("bo", "k", False), ("bd", "kd", True))   # (row field, history field, down)


def apply(prices, rows, days, hsyms, snaps, latest):
    """Sets r["bo"] / r["bd"] = 1 on today's rows that pass, and x["k"] / x["kd"] (stock indices) on each history day.
    Returns {field: (today's count, history days with at least one)}."""
    flags = {}

    def get(sym):
        if sym not in flags:
            pr = prices.get(sym)
            if not pr or len(pr["close"]) < 151:
                flags[sym] = None
            else:
                args = (pr["high"], pr["low"], pr["close"], pr["volume"])
                flags[sym] = (np.array(pr["dates"], dtype="datetime64[D]"),
                              {f: breakout(*args, down=dn) for f, _, dn in SCANS})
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
