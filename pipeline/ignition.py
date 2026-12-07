"""Theme ignition research (his ask, 7 Dec 2026): stocks that were quiet for months, then have big days together -
several stocks of one theme on the same day or within a few days - and go on to make big moves. Not a structural
breakout: the entry is the strong candle(s) that come together across the theme.

His examples: India PSU banks 18-25 Oct 2022; US quantum (IONQ 11 Oct 2024, QUBT 17 Oct, RGTI and QBTS 18 Oct,
all four 7 Nov 2024 = high-confluence day); US AI servers SMCI, NVDA, DELL 8 Jan 2024.

Run with IGNITION_RUN=1 (run-request "ignition": 1). Log only: symbols, dates and percentages (the repo is public).
  - calibrate(): what his examples' days looked like (gain vs the stock's usual daily range, volume vs normal,
    the 3 / 6 months before, distance from the 52-week high, which groups hold them).
  - search(): every theme and industry since 2021, clusters of big days among quiet members, ranked by what the
    ignited stocks did next.
"""
from collections import Counter, defaultdict

import numpy as np

EXAMPLES = {
    "in": [("PSU banks", "2022-10-14", "2022-10-28",
            ["SBIN", "BANKBARODA", "CANBK", "PNB", "UNIONBANK", "INDIANB", "BANKINDIA", "MAHABANK", "CENTRALBK", "IOB", "UCOBANK", "PSB"])],
    "us": [("Quantum", "2024-10-09", "2024-11-12", ["IONQ", "QUBT", "RGTI", "QBTS"]),
           ("AI servers", "2024-01-04", "2024-01-12", ["SMCI", "NVDA", "DELL"])],
}
# Big day and quiet-before rules (first pass; tuned on the examples)
P = dict(k_adr=2.0, min_gain=0.04, vr=2.0, clv=0.5, quiet63=(-0.35, 0.30), quiet126=0.50,
         window=5, min_hits=3, min_share=0.15, mkt_x=4.0, gap=40)


class Grid:
    def __init__(self, prices, divisor, min_price, start="2021-01-01"):
        counts = Counter(d for p in prices.values() if len(p["dates"]) > 250 for d in p["dates"])
        top = max(counts.values())
        self.days = sorted(d for d, n in counts.items() if n >= 0.5 * top and d >= start)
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
        return ((g.R >= np.maximum(P["k_adr"] * g.ADR, P["min_gain"])) & (g.VR >= P["vr"]) & (g.CLV >= P["clv"])
                & (g.TV20 >= floor) & g.ok_price)


def quiet(g):
    with np.errstate(invalid="ignore"):
        return (g.r63 >= P["quiet63"][0]) & (g.r63 <= P["quiet63"][1]) & ~(g.r126 > P["quiet126"])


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
    ign = big & quiet(g)
    liq = g.TV20 >= floor
    mshare = np.nansum(big & liq, 1) / np.maximum(1, np.nansum(liq, 1))
    D = np.array(g.days)
    W = P["window"]
    events = []
    for name, cols in G.items():
        cols = np.array(cols)
        I = ign[:, cols]
        L = liq[:, cols]
        last = -10 ** 9
        for t in range(130, g.n):
            if t - last < P["gap"]:
                continue
            win = I[max(0, t - W + 1):t + 1]
            hit = win.any(0)
            k = int(hit.sum())
            if k < P["min_hits"] or not I[t].any():
                continue
            nl = int(L[t].sum())
            if nl == 0 or k / nl < P["min_share"]:
                continue
            ms = float(np.mean(mshare[max(0, t - W + 1):t + 1]))
            if k / nl < P["mkt_x"] * ms * W:   # the group's share must stand far above the market's on those days
                continue
            last = t
            js = cols[hit]
            first = {int(j): int(max(0, t - W + 1) + np.argmax(I[max(0, t - W + 1):t + 1, list(cols).index(j)])) for j in js}
            f20 = [_fwd(g, j, t, 20) for j in js]; f60 = [_fwd(g, j, t, 60) for j in js]; b120 = [_best(g, j, t) for j in js]
            med = lambda xs: float(np.median([x for x in xs if x is not None])) if any(x is not None for x in xs) else None
            events.append(dict(name=name, t=t, start=min(first.values()), syms=[g.syms[j] for j in js], n=len(cols), nl=nl, k=k,
                               ms=ms, f20=med(f20), f60=med(f60), b120=med(b120),
                               big50=sum(1 for x in b120 if x is not None and x >= 0.5)))
    # the same burst seen through several groups: keep the group where it was the biggest share
    events.sort(key=lambda e: (-(e["k"] / e["nl"]), e["t"]))
    kept = []
    for e in events:
        if any(abs(e["t"] - x["t"]) <= W and len(set(e["syms"]) & set(x["syms"])) >= 0.5 * min(len(e["syms"]), len(x["syms"])) for x in kept):
            continue
        kept.append(e)
    judged = [e for e in kept if e["b120"] is not None and e["t"] + 60 < g.n]
    good = [e for e in judged if e["b120"] >= 0.5]
    log(f"Ignition {market}: {len(kept)} clusters since {D[130]} ({len(events)} before merging overlaps); {len(judged)} with 60+ days after; "
        f"{len(good)} where the typical ignited stock made +50% or more within 120 days")
    for e in sorted(kept, key=lambda e: -(e["b120"] or -1))[:80]:
        log(f"IGN {market} {D[e['start']]}..{D[e['t']]} | {e['name']} ({e['k']} of {e['nl']} liquid members; market {e['ms']:.1%} a day)"
            f" | {' '.join(e['syms'][:12])}{' …' if len(e['syms']) > 12 else ''} | median next 20d {pct(e['f20'])}, 60d {pct(e['f60'])},"
            f" best 120d {pct(e['b120'])}; {e['big50']} of {len(e['syms'])} made +50%")
    return kept


def run(market, prices, rows, themes, divisor, min_value, min_price, log):
    g = Grid(prices, divisor, min_price)
    G = groups(g, rows, themes)
    log(f"Ignition {market}: {len(g.syms)} stocks, {g.n} days ({g.days[0]}..{g.days[-1]}), {len(G)} groups")
    calibrate(market, g, G, min_value, log)
    search(market, g, G, min_value, log)
