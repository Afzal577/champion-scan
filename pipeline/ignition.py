"""Theme ignition research (his ask, 7 Dec 2026): stocks that were quiet for months, then have big days together -
several stocks of one theme on the same day or within a few days - and go on to make big moves. Not a structural
breakout: the entry is the strong candle(s) that come together across the theme.

His examples: India PSU banks 18-25 Oct 2022; US quantum (IONQ 11 Oct 2024, QUBT 17 Oct, RGTI and QBTS 18 Oct,
all four 7 Nov 2024 = high-confluence day); US AI servers SMCI, NVDA, DELL 8 Jan 2024.

Run with IGNITION_RUN=1 (run-request "ignition": 1). Log only: symbols, dates and percentages (the repo is public).
  - calibrate(): what his examples' days looked like (gain vs the stock's usual daily range, volume vs normal,
    the 3 / 6 months before, distance from the 52-week high, which groups hold them).
  - search(): every theme and industry since 2013 (2021 for stocks no longer listed), clusters of big days among quiet members, ranked by what the
    ignited stocks did next.
"""
from collections import Counter, defaultdict

import numpy as np

EXAMPLES = {
    "in": [("PSU banks", "2022-10-14", "2022-10-28",
            ["SBIN", "BANKBARODA", "CANBK", "PNB", "UNIONBANK", "INDIANB", "BANKINDIA", "MAHABANK", "CENTRALBK", "IOB", "UCOBANK", "PSB"]),
           ("Shipbuilders", "2022-08-22", "2022-08-31", ["MAZDOCK", "COCHINSHIP", "GRSE"]),
           ("Optical fibre", "2026-04-06", "2026-04-14", ["HFCL", "STLTECH", "STLNETWORK", "BIRLACABLE"])],
    "us": [("Quantum", "2024-10-09", "2024-11-12", ["IONQ", "QUBT", "RGTI", "QBTS"]),
           ("AI servers", "2024-01-04", "2024-01-12", ["SMCI", "NVDA", "DELL"])],
}
# Rules v2 (tuned on his examples, 7 Dec 2026):
#  big day = up 3%+ closing in the upper part of the day, and either 2x the stock's usual daily range, or 1.2x it on
#            2x normal volume (PSU banks +3-6% on 2-5x volume; quantum +9-34% = 1-2x range; SMCI / NVDA / DELL 2-2.7x
#            range on ~1.5x volume)
#  quiet before = 3 months before at most +35%, 6 months at most +50% (his examples: -48% to +46% over 6 months)
#  market-wide days don't count (more than 5% of all liquid stocks had a big day: e.g. US 6 Nov 2024)
#  cluster = 3+ quiet stocks with big days within 6 trading days, linked through small groups (themes / industries of
#            up to 60 liquid members) where 2+ members fired and the share that fired stands 4x above the market's
# v5 (his notes, 8 Dec 2026): two stocks can be enough (MAZDOCK + COCHINSHIP 26 Aug 2022; HFCL + STLTECH 9 Apr 2026),
# and they need not have been dead for months (SMCI / NVDA ran up, based, then broke out the same day): no 6-month
# limit; only a stock already up 50%+ in 3 months (mid-run) doesn't count.
P = dict(k_adr=2.0, k_adr_v=1.2, min_gain=0.03, vr=2.0, clv=0.6, quiet63=(-0.6, 0.50), quiet126=None, mkt_day=0.05,
         window=6, min_hits=2, grp_hits=2, grp_share=0.2, grp_cap=0.3, grp_max=60, mkt_x=3.0, gap=40)
# v3 (8 Dec): the share a group needs is 3x the market's, but never more than 30% (v2's 4x with no cap asked up to 70%
# of a group in busy years and lost India railways Apr 2023)


class Grid:
    def __init__(self, prices, divisor, min_price, start="2013-01-01"):
        counts = Counter(d for p in prices.values() if len(p["dates"]) > 250 for d in p["dates"])
        top = max(counts.values())   # before 2021 only today's listed stocks have candles (from the 2012 cache), so a lower bar
        self.days = sorted(d for d, n in counts.items() if n >= 0.2 * top and d >= start)
        D = np.array(self.days, dtype="datetime64[D]")
        self.syms, cols = [], {f: [] for f in "ohlcv"}
        for s, p in prices.items():
            if len(p["close"]) < 60:
                continue
            d = np.array(p["dates"], dtype="datetime64[D]")
            pos = np.searchsorted(D, d)
            ok = pos < len(D)
            ok[ok] &= D[pos[ok]] == d[ok]
            if ok.sum() < 60:
                continue
            self.syms.append(s)
            for f, k in zip("ohlcv", ("open", "high", "low", "close", "volume")):
                a = np.full(len(D), np.nan, np.float32)
                a[pos[ok]] = np.asarray(p[k], float)[ok]
                cols[f].append(a)
        self.col = {s: j for j, s in enumerate(self.syms)}
        O, H, L, C, V = (np.array(cols[f]).T for f in "ohlcv")
        n = len(D)
        with np.errstate(invalid="ignore", divide="ignore"):
            R = np.vstack([np.full((1, C.shape[1]), np.nan, np.float32), C[1:] / C[:-1] - 1])
            R[(R > 3) | (R < -0.8)] = np.nan
            rng = (H - L) / L
            rng[(rng > 1) | (rng < 0)] = np.nan
            self.ADR = _prior_mean(rng, 20)
            self.VR = V / _prior_mean(V, 50)
            self.CLV = np.where(H > L, (C - L) / (H - L), 0.5)
            TV = C * V / divisor
            self.TV20 = _prior_mean(TV, 20)
            self.r63 = _shift(C, 1) / _shift(C, 64) - 1
            self.r126 = _shift(C, 1) / _shift(C, 127) - 1
            hi = _prior_max(H, 252)
            self.off = 1 - _shift(C, 1) / hi
        self.C, self.H, self.R = C, H, R
        self.ok_price = C >= min_price
        self.n = n


def _shift(a, k):
    out = np.full_like(a, np.nan)
    out[k:] = a[:-k]
    return out


def _prior_mean(a, w):
    """Mean of the w values before each day (NaNs skipped, at least half present)."""
    x = np.nan_to_num(a, nan=0.0).astype(np.float64)
    m = (~np.isnan(a)).astype(np.float64)
    cs, cm = np.cumsum(x, 0), np.cumsum(m, 0)
    S = np.full(a.shape, np.nan); N = np.full(a.shape, np.nan)
    S[w:] = cs[w - 1:-1] - np.vstack([np.zeros((1, a.shape[1])), cs[:-w - 1]])
    N[w:] = cm[w - 1:-1] - np.vstack([np.zeros((1, a.shape[1])), cm[:-w - 1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        out = S / N
    out[N < w / 2] = np.nan
    return out.astype(np.float32)


def _prior_max(a, w):
    """Max of the w values before each day (van Herk / Gil-Werman blocks down the days axis)."""
    n, m = a.shape
    x = np.where(np.isnan(a), -np.inf, a).astype(np.float32)
    x = np.vstack([np.full((w - 1, m), -np.inf, np.float32), x])
    x = np.vstack([x, np.full(((-len(x)) % w, m), -np.inf, np.float32)])
    b = x.reshape(-1, w, m)
    pre = np.maximum.accumulate(b, axis=1).reshape(-1, m)
    suf = np.maximum.accumulate(b[:, ::-1], axis=1)[:, ::-1].reshape(-1, m)
    i = np.arange(n) + (w - 1)
    inc = np.maximum(suf[i - w + 1], pre[i])     # max over [t-w+1, t]
    out = np.full((n, m), np.nan, np.float32)
    out[1:] = inc[:-1]                           # the w days before t (t-w .. t-1)
    out[np.isinf(out)] = np.nan
    return out


def big_days(g, floor):
    with np.errstate(invalid="ignore"):
        strong = (g.R >= np.maximum(P["k_adr"] * g.ADR, P["min_gain"])) | ((g.R >= np.maximum(P["k_adr_v"] * g.ADR, P["min_gain"])) & (g.VR >= P["vr"]))
        return strong & (g.CLV >= P["clv"]) & (g.TV20 >= floor) & g.ok_price


def quiet(g):
    with np.errstate(invalid="ignore"):
        q = (g.r63 >= P["quiet63"][0]) & (g.r63 <= P["quiet63"][1])
        return q if P["quiet126"] is None else q & ~(g.r126 > P["quiet126"])


def _fwd(g, j, t, k):
    e = min(g.n - 1, t + k)
    if e <= t or np.isnan(g.C[t, j]):
        return None
    return float(g.C[e, j] / g.C[t, j] - 1)


def _best(g, j, t, k=120):
    e = min(g.n, t + 1 + k)
    seg = g.C[t + 1:e, j]
    if not len(seg) or np.all(np.isnan(seg)):
        return None
    return float(np.nanmax(seg) / g.C[t, j] - 1)


def groups(g, rows, themes):
    """name -> (kind, member columns): our themes (all members) and industries."""
    out = {}
    by_th = defaultdict(set)
    for r in rows:
        j = g.col.get(r["s"])
        if j is None:
            continue
        for ti, lv in r.get("th", []):
            by_th[ti].add(j)
    for ti, cols in by_th.items():
        if len(cols) >= 3:
            out["Theme: " + themes[ti]["name"]] = sorted(cols)
    by_ind = defaultdict(set)
    for r in rows:
        j = g.col.get(r["s"])
        if j is not None and r.get("ind"):
            by_ind[r["ind"]].add(j)
    for k, cols in by_ind.items():
        if len(cols) >= 3:
            out["Industry: " + k] = sorted(cols)
    return out


def pct(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.0f}%"


def calibrate(market, g, G, floor, log):
    big = big_days(g, floor)
    qt = quiet(g)
    liq = g.TV20 >= floor
    mshare = np.nansum(big & liq, 1) / np.maximum(1, np.nansum(liq, 1))
    D = np.array(g.days)
    for name, a, b, syms in EXAMPLES.get(market, []):
        t0, t1 = int(np.searchsorted(D, a)), int(np.searchsorted(D, b, side="right")) - 1
        have = [s for s in syms if s in g.col]
        log(f"Ignition example {market} {name}: {len(have)} of {len(syms)} in the data ({' '.join(s for s in syms if s not in g.col) or 'all'} missing)")
        for s in have:
            j = g.col[s]
            for t in range(t0, t1 + 1):
                if not (g.R[t, j] >= 0.03):
                    continue
                log(f"  {s} {D[t]}: gain {pct(g.R[t, j])} = {g.R[t, j] / g.ADR[t, j]:.1f}x its daily range | volume {g.VR[t, j]:.1f}x"
                    f" | close at {g.CLV[t, j]:.0%} of the day's range | 3M before {pct(g.r63[t, j])}, 6M {pct(g.r126[t, j])}"
                    f" | off 52w high {pct(g.off[t, j])} | big day {'yes' if big[t, j] else 'no'}, quiet before {'yes' if qt[t, j] else 'no'}"
                    f" | market big-day share {mshare[t]:.1%} | next 20d {pct(_fwd(g, j, t, 20))} 60d {pct(_fwd(g, j, t, 60))}"
                    f" best 120d {pct(_best(g, j, t))}")
        cols = {g.col[s] for s in have}
        shared = sorted(((len(cols & set(c)), k, len(c)) for k, c in G.items() if len(cols & set(c)) >= 2), reverse=True)[:6]
        log(f"  groups holding 2+ of them: " + "; ".join(f"{k} ({n} of its {m})" for n, k, m in shared) if shared else "  no group holds 2+ of them")


def search(market, g, G, floor, log, names=None):
    big = big_days(g, floor)
    liq = g.TV20 >= floor
    mshare = np.nansum(big & liq, 1) / np.maximum(1, np.nansum(liq, 1))
    ign = big & quiet(g) & (mshare < P["mkt_day"])[:, None]
    D = np.array(g.days)
    W = P["window"]
    # baseline (v4): the typical liquid stock's best close within 120 days from each day, to tell a theme from a tide
    fwd = _prior_max(g.C[::-1], 120)[::-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        allbest = np.where(liq, fwd / g.C - 1, np.nan)
    base = np.array([np.nanmedian(r) if np.isfinite(r).any() else np.nan for r in allbest])
    gl = [(name, np.array(cols)) for name, cols in G.items()]
    events, recent = [], []
    for t in range(130, g.n):
        a = max(0, t - W + 1)
        fired = ign[a:t + 1].any(0)
        if not ign[t].any():
            continue
        ms = float(np.mean(mshare[a:t + 1]))
        S = set(np.flatnonzero(fired & liq[t]).tolist())
        if len(S) < P["min_hits"]:
            continue
        active = []
        for name, cols in gl:
            nl = int(liq[t, cols].sum())
            if nl < 2 or nl > P["grp_max"]:
                continue
            hit = [int(j) for j in cols if int(j) in S]
            if len(hit) >= P["grp_hits"] and len(hit) / nl >= max(P["grp_share"], min(P["grp_cap"], P["mkt_x"] * ms * W)):
                active.append((name, hit, nl))
        if not active:
            continue
        # components: stocks linked through the active groups
        parent = {}
        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for _, hit, _ in active:
            for j in hit[1:]:
                parent[find(j)] = find(hit[0])
        comps = defaultdict(set)
        for _, hit, _ in active:
            for j in hit:
                comps[find(j)].add(j)
        for comp in comps.values():
            if len(comp) < P["min_hits"] or not any(ign[t, j] for j in comp):
                continue
            if any(t - rt <= P["gap"] and len(comp & rs) >= 0.5 * len(comp) for rt, rs in recent):
                continue
            recent.append((t, comp))
            js = sorted(comp)
            first = {j: a + int(np.argmax(ign[a:t + 1, j])) for j in js}
            grp = sorted(((len(set(h) & comp), name, nl) for name, h, nl in active if set(h) & comp), reverse=True)
            f20 = [_fwd(g, j, t, 20) for j in js]; f60 = [_fwd(g, j, t, 60) for j in js]; b120 = [_best(g, j, t) for j in js]
            med = lambda xs: float(np.median([x for x in xs if x is not None])) if any(x is not None for x in xs) else None
            events.append(dict(t=t, start=min(first.values()), syms=[g.syms[j] for j in js], groups=grp, ms=ms, base=float(base[t]),
                               f20=med(f20), f60=med(f60), b120=med(b120),
                               big50=sum(1 for x in b120 if x is not None and x >= 0.5), each=dict(zip([g.syms[j] for j in js], b120))))
    judged = [e for e in events if e["b120"] is not None and e["t"] + 60 < g.n]
    good = [e for e in judged if e["b120"] >= 0.5]
    log(f"Ignition {market}: {len(events)} clusters from {D[130]}; {len(judged)} with 60+ days after; "
        f"{len(good)} where the typical ignited stock made +50% or more within 120 days")
    for name, a_, b_, syms in EXAMPLES.get(market, []):
        hits = [e for e in events if a_ <= str(D[e["t"]]) <= b_ and len(set(e["syms"]) & set(syms)) >= 2]
        log(f"Ignition example check {name}: " + ("; ".join(f"{D[e['start']]}..{D[e['t']]} {' '.join(e['syms'][:10])}" for e in hits) if hits else "not found"))
    def line(e):
        gr = ", ".join(f"{n} {k}/{nl}" for k, n, nl in e["groups"][:3])
        top = " ".join(f"{s}{'' if v is None else f'({v * 100:+.0f}%)'}" for s, v in sorted(e["each"].items(), key=lambda x: -(x[1] if x[1] is not None else -9))[:12])
        return (f"IGN {market} {D[e['start']]}..{D[e['t']]} | {gr} | market {e['ms']:.1%} a day | {top}{' …' if len(e['syms']) > 12 else ''}"
                f" | median next 20d {pct(e['f20'])}, 60d {pct(e['f60'])}, best 120d {pct(e['b120'])}; {e['big50']} of {len(e['syms'])} made +50%"
                f" | typical stock best 120d {pct(e['base'])}")
    # strong (v5): the ignited stocks' median best 120 days beat the typical stock's by 30+ points, half made +50%
    strong = [e for e in events if e["b120"] is not None and np.isfinite(e["base"]) and e["b120"] - e["base"] >= 0.3
              and e["big50"] >= 0.5 * len(e["syms"])]
    by_year = Counter(str(D[e["t"]])[:4] for e in events); by_year_s = Counter(str(D[e["t"]])[:4] for e in strong)
    log(f"Ignition {market} by year (strong / all): " + " ".join(f"{y} {by_year_s[y]}/{by_year[y]}" for y in sorted(by_year)))
    for e in sorted(strong, key=lambda e: e["t"])[:600]:   # every strong one, in date order
        log(line(e))
    return events


def run(market, prices, rows, themes, divisor, min_value, min_price, log, longd=None, with_old_daily=None):
    if longd and with_old_daily:   # the cached daily candles from 2012 in front, for stocks listed today
        prices = {s: with_old_daily(p, (longd.get(s) or {}).get("d")) for s, p in prices.items()}
    g = Grid(prices, divisor, min_price)
    G = groups(g, rows, themes)
    log(f"Ignition {market}: {len(g.syms)} stocks, {g.n} days ({g.days[0]}..{g.days[-1]}), {len(G)} groups")
    calibrate(market, g, G, min_value, log)
    search(market, g, G, min_value, log)
