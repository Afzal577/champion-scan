"""Fresh-uptrend watchlist (Afzal, 5 Dec 2026).

Start with every stock and remove only the clear cases:
  1. Daily uptrend: closed above its 30-day SMA on at least 65% of the last 126 trading days.
  2. Fresh downtrend: today's close is below a falling 30-day SMA (lower than 10 days ago),
     and the close was below it on at least 80% of the last 60 trading days.
  3. Weekly uptrend: the weekly close stayed above a rising 30-week SMA (not lower than 4 weeks
     earlier) in at least 23 of the last 26 weeks. The current week counts with today's close.
Everything else stays: dead stocks, ranges, bases after a decline, early turns.
Cut-offs were set on his 11 keep / 3 exclude example charts (NVDA, PANW, CRWD, NSIT, RGTI, QBTS,
QUBT, UCOBANK, J&KBANK, SOUTHBANK, STYLEBAAZA vs CPPLUS, INDHOTEL 2024 and 2026).
For now this only writes counts to the log (no page change).
"""
import numpy as np

P = dict(sma=30, n1=126, t1=0.65, n2=60, t2=0.80, fall=10, wsma=30, nw=26, tw=23, wrise=4)

# His example charts: (symbol, date, expected) with "stay" = must be on the list that day
EXAMPLES = {
    "in": [("UCOBANK", "2022-10-27", "stay"), ("J&KBANK", "2022-10-25", "stay"), ("SOUTHBANK", "2022-09-15", "stay"),
           ("STYLEBAAZA", "2026-11-13", "stay"), ("INDHOTEL", "2024-07-23", "out"), ("INDHOTEL", "2026-10-16", "out"),
           ("CPPLUS", "2026-12-04", "out")],
    "us": [("NVDA", "2023-02-01", "stay"), ("PANW", "2026-05-07", "stay"), ("CRWD", "2026-05-07", "stay"),
           ("NSIT", "2026-05-08", "stay"), ("RGTI", "2024-10-17", "stay"), ("QBTS", "2024-11-07", "stay"),
           ("QUBT", "2024-10-17", "stay")],
}


def _sma(a, n):
    out = np.full(len(a), np.nan)
    if len(a) >= n:
        c = np.concatenate([[0.0], np.cumsum(a)])
        out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def _rolling_sum(x, n):
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    lo = np.maximum(0, i + 1 - n)
    return c[i + 1] - c[lo], (i + 1 - lo)


class Stock:
    """Daily arrays for one stock; check(i) gives the result as of bar i."""

    def __init__(self, dates, close, p=P):
        self.p = p
        c = np.asarray(close, float)
        self.c = c
        self.d64 = np.array(dates, dtype="datetime64[D]")
        s = _sma(c, p["sma"])
        self.s = s
        have = np.isfinite(s)
        above = (c > s) & have
        below = (c < s) & have
        self.up, _ = _rolling_sum(above.astype(float), p["n1"])
        self.up_n, _ = _rolling_sum(have.astype(float), p["n1"])
        self.dn, _ = _rolling_sum(below.astype(float), p["n2"])
        self.dn_n, _ = _rolling_sum(have.astype(float), p["n2"])
        wk = (self.d64.astype("int64") + 3) // 7          # Monday-start weeks
        last = np.flatnonzero(np.r_[wk[1:] != wk[:-1], True])
        self.wk, self.wlast = wk, last                     # index of each week's last bar

    def check(self, i):
        """Returns (reason or None, details). reason: 'up' daily uptrend, 'down' fresh downtrend, 'week' weekly uptrend."""
        p = self.p
        c, s = self.c, self.s
        det = {}
        n_up = self.up_n[i]
        if n_up >= 60:
            det["up"] = (int(self.up[i]), int(n_up))
            if self.up[i] >= p["t1"] * n_up:
                return "up", det
        if np.isfinite(s[i]) and i >= p["fall"] and np.isfinite(s[i - p["fall"]]) and self.dn_n[i] >= p["n2"]:
            det["dn"] = int(self.dn[i])
            if c[i] < s[i] and s[i] < s[i - p["fall"]] and self.dn[i] >= p["t2"] * p["n2"]:
                return "down", det
        # weekly: completed weeks before this bar's week, then this bar's close for the current week
        done = self.wlast[self.wlast < i]
        done = done[self.wk[done] < self.wk[i]]
        wc = np.r_[c[done], c[i]]
        need = p["wsma"] + p["nw"] + p["wrise"]
        if len(wc) >= need:
            ws = _sma(wc, p["wsma"])
            k = np.arange(len(wc) - p["nw"], len(wc))
            ok = (wc[k] > ws[k]) & (ws[k] >= ws[k - p["wrise"]])
            det["wk"] = int(ok.sum())
            if ok.sum() >= p["tw"]:
                return "week", det
        return None, det

    def at(self, day):
        i = int(np.searchsorted(self.d64, np.datetime64(day), side="right")) - 1
        return i


def report(market, prices, rows, days, hsyms, snaps, log):
    """Counts only: latest day, month-ends over the last two years, examples, names near each cut-off."""
    cache = {}

    def get(sym):
        if sym not in cache:
            pr = prices.get(sym)
            cache[sym] = Stock(pr["dates"], pr["close"]) if pr and len(pr["close"]) >= 60 else None
        return cache[sym]

    latest = max(prices[r["s"]]["dates"][-1] for r in rows)
    res = {}
    for r in rows:
        st = get(r["s"])
        if st is None:
            continue
        i = st.at(latest)
        if i < 0:
            continue
        res[r["s"]] = st.check(i)
    n = len(res)
    cnt = {k: sum(1 for v in res.values() if v[0] == k) for k in ("up", "week", "down")}
    stay = sum(1 for v in res.values() if v[0] is None)
    log(f"Fresh list {market} on {latest}: {stay} of {n} rated stocks stay | out: daily uptrend {cnt['up']}, "
        f"weekly uptrend {cnt['week']}, fresh downtrend {cnt['down']}")

    # month-ends over the last 24 months, on that day's rated stocks
    if days:
        ends = [days[t] for t in range(len(days)) if t + 1 == len(days) or days[t + 1][:7] != days[t][:7]][-24:]
        parts = []
        for d in ends:
            t = days.index(d)
            ss = [hsyms[j] for j in snaps[t]["i"]]
            k = tot = 0
            for sym in ss:
                st = get(sym)
                if st is None:
                    continue
                i = st.at(d)
                if i < 0:
                    continue
                tot += 1
                k += st.check(i)[0] is None
            parts.append(f"{d[:7]} {k}/{tot}")
        log(f"Fresh list {market} by month-end (stay/rated): " + ", ".join(parts))

    ex = EXAMPLES.get(market) or []
    if ex:
        out = []
        for sym, d, want in ex:
            st = get(sym)
            if st is None:
                out.append(f"{sym} {d} no data")
                continue
            i = st.at(d)
            why, det = st.check(i) if i >= 0 else ("no data", {})
            got = "stay" if why is None else f"out ({why})"
            up = det.get("up")
            out.append(f"{sym} {d} {got} [above {up[0]}/{up[1]} days, weeks {det.get('wk', '-')}/26]"
                       + ("" if (why is None) == (want == "stay") else " <- differs from his chart"))
        log(f"Fresh list {market} examples: " + "; ".join(out))

    # names just either side of the daily and weekly cut-offs today (symbols only)
    t1 = P["t1"]
    near_keep = sorted((s for s, v in res.items() if v[0] is None and "up" in v[1]
                        and t1 - 0.08 <= v[1]["up"][0] / v[1]["up"][1] < t1), key=lambda s: -res[s][1]["up"][0])[:10]
    near_out = sorted((s for s, v in res.items() if v[0] == "up"
                       and v[1]["up"][0] / v[1]["up"][1] < t1 + 0.08), key=lambda s: res[s][1]["up"][0])[:10]
    near_wk = sorted((s for s, v in res.items() if v[0] is None and v[1].get("wk", 0) >= P["tw"] - 3),
                     key=lambda s: -res[s][1]["wk"])[:10]
    log(f"Fresh list {market} just under the daily cut-off (stay): {', '.join(near_keep) or '-'}")
    log(f"Fresh list {market} just over the daily cut-off (out): {', '.join(near_out) or '-'}")
    log(f"Fresh list {market} close to the weekly cut-off (stay): {', '.join(near_wk) or '-'}")
