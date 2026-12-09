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
import math
import re
from collections import Counter, defaultdict

import numpy as np

import scans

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
P = dict(k_adr=2.0, k_adr_v=1.2, min_gain=0.03, vr=2.0, clv=0.6, quiet63=(-0.6, 0.50), quiet126=None,
         window=3, min_hits=2, grp_max=60, power_vr=4.0, max_chance=0.01, min_s=3.0, gap=15, z_min=3.5)
# pass A (8 Dec 2026, his calls): big day = the Big Gainers scan; pairs count; no quiet / mid-run filter (STLTECH was
# up 96% in 3 months on 9 Apr 2026). Clusters are judged by how unlikely they are on that market (see search()).
# v3 (8 Dec): the share a group needs is 3x the market's, but never more than 30% (v2's 4x with no cap asked up to 70%
# of a group in busy years and lost India railways Apr 2023)


class Grid:
    def __init__(self, prices, divisor, min_price, start="2013-01-01"):
        counts = Counter(d for p in prices.values() if len(p["dates"]) > 250 for d in p["dates"])
        top = max(counts.values())   # before 2021 only today's listed stocks have candles (from the 2012 cache), so a lower bar
        self.days = sorted(d for d, n in counts.items() if n >= 0.2 * top and d >= start)
        D = np.array(self.days, dtype="datetime64[D]")
        self.syms, cols, flags = [], {f: [] for f in "ohlcv"}, {"bo": [], "bd": []}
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
            for f, down in (("bo", False), ("bd", True)):   # his Big Gainers / Big Losers scans, on the stock's own candles
                a = np.zeros(len(D), bool)
                a[pos[ok]] = scans.breakout(p["high"], p["low"], p["close"], p["volume"], down=down)[ok]
                flags[f].append(a)
        self.col = {s: j for j, s in enumerate(self.syms)}
        O, H, L, C, V = (np.array(cols[f]).T for f in "ohlcv")
        self.BO, self.BD = np.array(flags["bo"]).T, np.array(flags["bd"]).T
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


def big_days(g, floor, down=False):
    """His call (8 Dec 2026): a big day is a Big Gainers day (a big losing day a Big Losers day) of the app's scan."""
    return (g.BD if down else g.BO) & (g.TV20 >= floor) & g.ok_price


def quiet(g):
    with np.errstate(invalid="ignore"):
        q = (g.r63 >= P["quiet63"][0]) & (g.r63 <= P["quiet63"][1])
        return q if P["quiet126"] is None else q & ~(g.r126 > P["quiet126"])


def _fwd(g, j, t, k):
    e = min(g.n - 1, t + k)
    if e <= t or np.isnan(g.C[t, j]):
        return None
    return float(g.C[e, j] / g.C[t, j] - 1)


def _best(g, j, t, k=120, down=False):
    """Best close within k days (worst close, for the losers), against the close on day t."""
    e = min(g.n, t + 1 + k)
    seg = g.C[t + 1:e, j]
    if not len(seg) or np.all(np.isnan(seg)):
        return None
    return float((np.nanmin(seg) if down else np.nanmax(seg)) / g.C[t, j] - 1)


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
                if not (g.R[t, j] >= 0.03 or big[t, j]):
                    continue
                log(f"  {s} {D[t]}: gain {pct(g.R[t, j])} = {g.R[t, j] / g.ADR[t, j]:.1f}x its daily range | volume {g.VR[t, j]:.1f}x"
                    f" | close at {g.CLV[t, j]:.0%} of the day's range | 3M before {pct(g.r63[t, j])}, 6M {pct(g.r126[t, j])}"
                    f" | off 52w high {pct(g.off[t, j])} | Big Gainers {'yes' if big[t, j] else 'no'}, not mid-run {'yes' if qt[t, j] else 'no'}"
                    f" | market big-day share {mshare[t]:.1%} | next 20d {pct(_fwd(g, j, t, 20))} 60d {pct(_fwd(g, j, t, 60))}"
                    f" best 120d {pct(_best(g, j, t))}")
        cols = {g.col[s] for s in have}
        shared = sorted(((len(cols & set(c)), k, len(c)) for k, c in G.items() if len(cols & set(c)) >= 2), reverse=True)[:6]
        log(f"  groups holding 2+ of them: " + "; ".join(f"{k} ({n} of its {m})" for n, k, m in shared) if shared else "  no group holds 2+ of them")


def _binom_sf(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if p <= 0:
        return 0.0
    p = min(p, 0.999999)
    return float(min(1.0, sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))))


def search(market, g, G, floor, log, down=False):
    """Pass A (8 Dec 2026). A cluster = a theme or industry where so many members had a Big Gainers day (Big Losers,
    down=True) within 3 trading days that it would rarely happen by chance on such a market: the chance is a binomial
    tail on the day's market-wide share of such days, taken two ways - any scan day, and power days (the scan day
    with volume 4x+ its 50-day average) - and the smaller one counts. Surprise = -log10(chance). Groups are scored
    on their own; clusters in different groups that share a stock within 3 days are merged."""
    tag = "LOS" if down else "IGN"
    big = big_days(g, floor, down)
    liq = g.TV20 >= floor
    with np.errstate(invalid="ignore"):
        power = big & (g.VR >= P["power_vr"])
    nl_all = np.maximum(1, np.nansum(liq, 1))
    ms = np.nansum(big & liq, 1) / nl_all
    mp = np.nansum(power & liq, 1) / nl_all
    cut = max(float(np.nanpercentile(ms[130:], 95)), 3 * float(np.nanmedian(ms[130:])), 0.02)
    busy = ms >= cut
    D = np.array(g.days)
    W = P["window"]
    log(f"{tag} {market}: a {'Big Losers' if down else 'Big Gainers'} day hits {np.nanmedian(ms[130:]):.1%} of liquid stocks on a typical day"
        f" ({np.nanmedian(mp[130:]):.2%} with 4x volume); days above {cut:.1%} are left out")
    ext = _prior_max((-g.C if down else g.C)[::-1], 120)[::-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        allx = np.where(liq, (-ext if down else ext) / g.C - 1, np.nan)
    base = np.array([np.nanmedian(r) if np.isfinite(r).any() else np.nan for r in allx])
    raw = []
    for name, cols in G.items():
        cols = np.array(cols)
        B = big[:, cols] & ~busy[:, None]; Pw = power[:, cols] & ~busy[:, None]; L = liq[:, cols]
        last = -10 ** 9
        for t in range(130, g.n):
            if not B[t].any():
                continue
            a = max(0, t - W + 1)
            hit = B[a:t + 1].any(0) & L[t]; k = int(hit.sum())
            if k < P["min_hits"]:
                continue
            n = int(L[t].sum())
            if n < 2 or n > P["grp_max"]:
                continue
            pb = 1 - (1 - float(np.mean(ms[a:t + 1]))) ** W
            pp = 1 - (1 - float(np.mean(mp[a:t + 1]))) ** W
            kp = int((Pw[a:t + 1].any(0) & L[t]).sum())
            chance = min(_binom_sf(k, n, pb), _binom_sf(kp, n, pp) if kp >= P["min_hits"] else 1.0)
            if chance > P["max_chance"]:
                continue
            last = t
            raw.append(dict(t=t, a=a, name=name, n=n, k=k, kp=kp, js=set(cols[hit].tolist()), chance=chance))
    # merge: same stocks within W days -> one cluster (keeps the most surprising group's name first)
    raw.sort(key=lambda e: (e["t"], e["chance"]))
    merged = []
    for e in raw:
        m = next((x for x in merged if e["t"] - x["t"] <= W and len(x["js"] & e["js"]) >= max(1, 0.5 * min(len(x["js"]), len(e["js"])))), None)
        if m:
            m["js"] |= e["js"]; m["groups"].append((e["k"], e["name"], e["n"])); m["chance"] = min(m["chance"], e["chance"])
            m["t"] = max(m["t"], e["t"]); m["a"] = min(m["a"], e["a"]); m["kp"] = max(m["kp"], e["kp"])
        else:
            merged.append(dict(t=e["t"], a=e["a"], js=set(e["js"]), groups=[(e["k"], e["name"], e["n"])], chance=e["chance"], kp=e["kp"]))
    # one per burst: a cluster whose stocks mostly fired in a cluster in the last 40 days is a continuation
    events, recent = [], []
    for m in merged:
        if any(m["t"] - rt <= P["gap"] and len(m["js"] & rs) >= max(2, 0.5 * len(m["js"])) for rt, rs in recent):
            continue
        recent.append((m["t"], m["js"]))
        t = m["t"]; js = sorted(m["js"])
        ext120 = [_best(g, j, t, down=down) for j in js]
        med = lambda xs: float(np.median([x for x in xs if x is not None and np.isfinite(x)])) if any(x is not None and np.isfinite(x) for x in xs) else None
        lvl = -0.3 if down else 0.5
        first = [a_ for a_ in [m["a"] + int(np.argmax(big[m["a"]:t + 1, j])) for j in js]]
        events.append(dict(t=t, start=min(first), syms=[g.syms[j] for j in js], groups=sorted(m["groups"], reverse=True),
                           s=-math.log10(max(m["chance"], 1e-300)), kp=m["kp"], ms=float(ms[t]), base=float(base[t]),
                           f20=med([_fwd(g, j, t, 20) for j in js]), f60=med([_fwd(g, j, t, 60) for j in js]), b120=med(ext120),
                           prior=med([float(g.r126[t, j]) for j in js]), off=med([float(g.off[t, j]) for j in js]),
                           big50=sum(1 for x in ext120 if x is not None and (x <= lvl if down else x >= lvl)),
                           each=dict(zip([g.syms[j] for j in js], ext120))))
    word = "worst" if down else "best"
    judged = [e for e in events if e["b120"] is not None and e["t"] + 60 < g.n and np.isfinite(e["base"])]
    edge = lambda e: (e["base"] - e["b120"]) if down else (e["b120"] - e["base"])
    log(f"{tag} {market}: {len(events)} clusters from {D[130]} at chance <= {P['max_chance']}; {len(judged)} with 60+ days after")
    for lo, hi in ((2, 3), (3, 4), (4, 6), (6, 999)):   # does a more surprising cluster lead to a bigger move?
        grp = [e for e in judged if lo <= e["s"] < hi]
        if grp:
            win = sum(1 for e in grp if edge(e) >= (0.15 if down else 0.3) and e["big50"] >= 0.5 * len(e["syms"]))
            log(f"{tag} {market} surprise {lo}-{hi}: {len(grp)} clusters, {win} strong ({win / len(grp):.0%}), median edge "
                f"{np.median([edge(e) for e in grp]) * 100:+.0f} points vs the typical stock")
    def rate(label, buckets, f):   # strong share and edge for each bucket of one feature
        parts = []
        for lo, hi, nm in buckets:
            grp = [e for e in judged if f(e) is not None and lo <= f(e) < hi]
            if grp:
                win = sum(1 for e in grp if edge(e) >= (0.15 if down else 0.3) and e["big50"] >= 0.5 * len(e["syms"]))
                parts.append(f"{nm}: {len(grp)}, {win / len(grp):.0%} strong, edge {np.median([edge(e) for e in grp]) * 100:+.0f}")
        log(f"{tag} {market} by {label} | " + " | ".join(parts))
    inf = float("inf")
    rate("distance from 52w high", ((-inf, 0.05, "<5%"), (0.05, 0.15, "5-15%"), (0.15, 0.3, "15-30%"), (0.3, 0.5, "30-50%"), (0.5, inf, "50%+")), lambda e: e["off"])
    rate("prior 6 months", ((-inf, -0.2, "<-20%"), (-0.2, 0.1, "-20..+10%"), (0.1, 0.4, "+10..40%"), (0.4, 1.0, "+40..100%"), (1.0, inf, "100%+")), lambda e: e["prior"])
    rate("4x-volume days", ((0, 1, "0"), (1, 2, "1"), (2, 3, "2"), (3, inf, "3+")), lambda e: e["kp"])
    rate("cluster size", ((2, 3, "2"), (3, 4, "3"), (4, 6, "4-5"), (6, inf, "6+")), lambda e: len(e["syms"]))
    rate("market's typical best/worst 120d", ((-inf, 0.1, "<10%"), (0.1, 0.2, "10-20%"), (0.2, 0.35, "20-35%"), (0.35, inf, "35%+")), lambda e: abs(e["base"]))
    if not down:
        for name, a_, b_, syms in EXAMPLES.get(market, []):
            ranked = sorted(events, key=lambda e: -e["s"])
            hits = [e for e in events if a_ <= str(D[e["t"]]) <= b_ and len(set(e["syms"]) & set(syms)) >= 2]
            log(f"Ignition example check {name}: " + ("; ".join(
                f"{D[e['start']]}..{D[e['t']]} surprise {e['s']:.1f} (top {100 * (ranked.index(e) + 1) / len(ranked):.0f}% of all clusters)"
                f" {' '.join(e['syms'][:10])} | off high {pct(e['off'])}, prior 6M {pct(e['prior'])}, {e['kp']} on 4x volume,"
                f" best 120d {pct(e['b120'])} vs typical {pct(e['base'])}" for e in hits) if hits else "not found"))
    def line(e):
        gr = ", ".join(f"{n} {k}/{nl}" for k, n, nl in e["groups"][:3])
        key = (lambda x: x[1] if x[1] is not None else 9) if down else (lambda x: -(x[1] if x[1] is not None else -9))
        top = " ".join(f"{s}{'' if v is None else f'({v * 100:+.0f}%)'}" for s, v in sorted(e["each"].items(), key=key)[:12])
        return (f"{tag} {market} {D[e['start']]}..{D[e['t']]} | surprise {e['s']:.1f}, {e['kp']} on 4x volume | {gr} | market {e['ms']:.1%}"
                f" | {top}{' …' if len(e['syms']) > 12 else ''} | before: 6M {pct(e['prior'])}, off 52w high {pct(e['off'])}"
                f" | median next 20d {pct(e['f20'])}, 60d {pct(e['f60'])}, {word} 120d {pct(e['b120'])};"
                f" {e['big50']} of {len(e['syms'])} {'fell 30%+' if down else 'made +50%'} | typical stock {word} 120d {pct(e['base'])}")
    strong = [e for e in judged if e["s"] >= P["min_s"] and edge(e) >= (0.15 if down else 0.3) and e["big50"] >= 0.5 * len(e["syms"])]
    by_year = Counter(str(D[e["t"]])[:4] for e in judged if e["s"] >= P["min_s"]); by_year_s = Counter(str(D[e["t"]])[:4] for e in strong)
    log(f"{tag} {market}: surprise {P['min_s']}+: {sum(by_year.values())} clusters, {len(strong)} strong; by year (strong / all): "
        + " ".join(f"{y} {by_year_s[y]}/{by_year[y]}" for y in sorted(by_year)))
    for e in sorted(strong, key=lambda e: e["t"])[:500]:
        log(line(e))
    return events


def _base_arr(g, floor, down=False):
    """The typical liquid stock's best (worst) close within 120 days, for every day."""
    liq = g.TV20 >= floor
    ext = _prior_max((-g.C if down else g.C)[::-1], 120)[::-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        allx = np.where(liq, (-ext if down else ext) / g.C - 1, np.nan)
    return np.array([np.nanmedian(r) if np.isfinite(r).any() else np.nan for r in allx])


def _measure(g, t, js, big, base, down=False):
    """One event's figures from its day and its stocks (pass B's own measures)."""
    ext120 = [_best(g, j, t, down=down) for j in js]
    ok = [x for x in ext120 if x is not None and np.isfinite(x)]
    lvl = -0.3 if down else 0.5
    with np.errstate(invalid="ignore"):
        kp = int(np.sum(np.nanmax(np.where(big[max(0, t - 4):t + 1, js], g.VR[max(0, t - 4):t + 1, js], 0), 0) >= P["power_vr"]))
    med = lambda xs: float(np.nanmedian(xs)) if np.isfinite(xs).any() else None
    return dict(t=t, syms=[g.syms[j] for j in js], base=float(base[t]),
                b120=float(np.median(ok)) if ok else None, each=dict(zip([g.syms[j] for j in js], ext120)),
                big50=sum(1 for x in ok if (x <= lvl if down else x >= lvl)), kp=kp,
                off=med(np.array([g.off[t, j] for j in js], float)), prior=med(np.array([g.r126[t, j] for j in js], float)),
                f60=med(np.array([np.nan if _fwd(g, j, t, 60) is None else _fwd(g, j, t, 60) for j in js], float)))


def apply_fixes(g, G, D, B, fixes, floor, log, market):
    """His corrections from his review notes (9 Dec 2026): a different day, stocks added or dropped, a second date, or
    the event replaced. Each fix names the event as listed ("g" group, "d" day); it is matched to the same group's
    event nearest that day (within 14 days). "nd" new day, "set" exact stocks, "add" / "drop", "also" extra events,
    "replace" a list of {g, d, st} that take its place. Corrected events carry the listed key so his mark stays."""
    if not fixes:
        return B
    big = big_days(g, floor, False)
    liq = g.TV20 >= floor
    base = _base_arr(g, floor, False)
    Dn = np.array(D, dtype="datetime64[D]")
    def day_ix(d):
        t = int(np.searchsorted(Dn, np.datetime64(d)))
        return t if t < g.n else None
    def make(name, d, syms, k0):
        t = day_ix(d)
        js = [g.col[x] for x in syms if x in g.col and t is not None and np.isfinite(g.C[t, g.col[x]])]
        if t is None or not js:
            return None
        e = _measure(g, t, js, big, base)
        cols = G.get(name)
        e.update(name=name, n=int(np.sum(liq[t, cols])) if cols else len(js), z=None, his=1, k0=k0)
        return e
    done = 0
    for f in fixes:
        d0 = np.datetime64(f["d"])
        near = [e for e in B if e["name"] == f["g"] and abs(int((Dn[e["t"]] - d0).astype(int))) <= 14]
        m = min(near, key=lambda e: abs(int((Dn[e["t"]] - d0).astype(int)))) if near else None
        k0 = [f["g"], f["d"]]
        new = []
        if f.get("replace"):
            new = [make(r["g"], r["d"], r["st"], [r["g"], r["d"]] if f.get("fresh") else k0) for r in f["replace"]]
            for e in new:
                if e and f.get("fresh"):
                    e["hk"] = 1
        else:
            syms = list(f.get("set") or (m["syms"] if m else []))
            syms = [x for x in syms if x not in set(f.get("drop", []))] + [x for x in f.get("add", []) if x not in syms]
            new = [make(f["g"], f.get("nd") or (D[m["t"]] if m else f["d"]), syms, k0)]
            new += [make(r.get("g", f["g"]), r["d"], r["st"], k0) for r in f.get("also", [])]
        new = [e for e in new if e]
        if m is not None and new:
            B.remove(m)
        B.extend(new)
        done += 1 if new else 0
    log(f"Ignitions {market}: {done} of {len(fixes)} of his corrections applied")
    return B


def search_b(market, g, G, floor, log, down=False):
    """Pass B (8 Dec 2026), built differently from pass A to check it: a group's equal-weight move against the
    market's median stock, as a z-score on the group's own last 250 days; an event is a day or a 3-day stretch at
    3.5+ sd (below -3.5 for the losers) with 2+ members on a Big Gainers (Big Losers) day. No binomial test, no
    merging across groups: overlapping groups keep only the one with the biggest z."""
    tag = "LOSB" if down else "IGNB"
    big = big_days(g, floor, down)
    liq = g.TV20 >= floor
    with np.errstate(invalid="ignore"):
        R = np.where(liq, g.R, np.nan)
        mkt = np.nanmedian(R, 1)
    ext = _prior_max((-g.C if down else g.C)[::-1], 120)[::-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        allx = np.where(liq, (-ext if down else ext) / g.C - 1, np.nan)
    base = np.array([np.nanmedian(r) if np.isfinite(r).any() else np.nan for r in allx])
    sign = -1.0 if down else 1.0
    raw = []
    for name, cols in G.items():
        cols = np.array(cols)
        with np.errstate(invalid="ignore"):
            nl = np.sum(liq[:, cols], 1)
            ex = np.nanmean(R[:, cols], 1) - mkt
        ex[(nl < 2) | (nl > P["grp_max"])] = np.nan
        ex3 = np.convolve(np.nan_to_num(ex), np.ones(3), "full")[:len(ex)]
        for series, w in ((ex, 1), (ex3, 3)):
            x = np.nan_to_num(series)
            cs = np.cumsum(np.r_[0, x]); cs2 = np.cumsum(np.r_[0, x * x])
            for t in range(260, g.n):
                if not np.isfinite(ex[t]):
                    continue
                m = (cs[t] - cs[t - 250]) / 250; v = (cs2[t] - cs2[t - 250]) / 250 - m * m
                if v <= 0:
                    continue
                z = sign * (x[t] - m) / math.sqrt(v)
                if z < P["z_min"]:
                    continue
                a = t - w + 1
                fired = big[max(0, a - 2):t + 1, cols].any(0) & liq[t, cols]
                if fired.sum() < 2:
                    continue
                raw.append(dict(t=t, name=name, z=z, js=set(cols[fired].tolist()), n=int(nl[t])))
    # the FIRST event of a move is kept (his aim is the ignition): a later event of the same stocks within 60 days is
    # the same move. On the same day, the group with the biggest z names it.
    raw.sort(key=lambda e: (e["t"], -e["z"]))
    kept = []
    for e in raw:
        if any(0 <= e["t"] - k["t"] <= 60 and len(e["js"] & k["js"]) >= max(1, 0.5 * min(len(e["js"]), len(k["js"]))) for k in kept):
            continue
        kept.append(e)
    events = []
    for e in sorted(kept, key=lambda e: e["t"]):
        t = e["t"]; js = sorted(e["js"])
        ext120 = [_best(g, j, t, down=down) for j in js]
        ok = [x for x in ext120 if x is not None and np.isfinite(x)]
        lvl = -0.3 if down else 0.5
        with np.errstate(invalid="ignore"):
            kp = int(np.sum(np.nanmax(np.where(big[max(0, t - 4):t + 1, js], g.VR[max(0, t - 4):t + 1, js], 0), 0) >= P["power_vr"]))
        med = lambda xs: float(np.nanmedian(xs)) if np.isfinite(xs).any() else None
        events.append(dict(t=t, name=e["name"], n=e["n"], z=e["z"], syms=[g.syms[j] for j in js], base=float(base[t]),
                           b120=float(np.median(ok)) if ok else None, each=dict(zip([g.syms[j] for j in js], ext120)),
                           big50=sum(1 for x in ok if (x <= lvl if down else x >= lvl)), kp=kp,
                           off=med(np.array([g.off[t, j] for j in js], float)), prior=med(np.array([g.r126[t, j] for j in js], float)),
                           f60=med(np.array([np.nan if _fwd(g, j, t, 60) is None else _fwd(g, j, t, 60) for j in js], float))))
    D = np.array(g.days)
    edge = lambda e: (e["base"] - e["b120"]) if down else (e["b120"] - e["base"])
    judged = [e for e in events if e["b120"] is not None and e["t"] + 60 < g.n and np.isfinite(e["base"])]
    strong = [e for e in judged if edge(e) >= (0.15 if down else 0.3) and e["big50"] >= 0.5 * len(e["syms"])]
    log(f"{tag} {market}: {len(events)} events at {P['z_min']}+ sd; {len(judged)} judged; {len(strong)} strong ({len(strong) / max(1, len(judged)):.0%});"
        f" median edge {np.median([edge(e) for e in judged]) * 100 if judged else 0:+.0f} points vs the typical stock")
    win = lambda e: edge(e) >= (0.15 if down else 0.3) and e["big50"] >= 0.5 * len(e["syms"])
    def rate(label, buckets, f):
        parts = []
        for lo, hi, nm in buckets:
            grp = [e for e in judged if f(e) is not None and lo <= f(e) < hi]
            if grp:
                parts.append(f"{nm}: {len(grp)}, {sum(map(win, grp)) / len(grp):.0%} strong, edge {np.median([edge(e) for e in grp]) * 100:+.0f}")
        log(f"{tag} {market} by {label} | " + " | ".join(parts))
    inf = float("inf")
    rate("z", ((3.5, 4, "3.5-4"), (4, 5, "4-5"), (5, 7, "5-7"), (7, inf, "7+")), lambda e: e["z"])
    rate("distance from 52w high", ((-inf, 0.05, "<5%"), (0.05, 0.15, "5-15%"), (0.15, 0.3, "15-30%"), (0.3, 0.5, "30-50%"), (0.5, inf, "50%+")), lambda e: e["off"])
    rate("prior 6 months", ((-inf, -0.2, "<-20%"), (-0.2, 0.1, "-20..+10%"), (0.1, 0.4, "+10..40%"), (0.4, 1.0, "+40..100%"), (1.0, inf, "100%+")), lambda e: e["prior"])
    rate("4x-volume days", ((0, 1, "0"), (1, 2, "1"), (2, inf, "2+")), lambda e: e["kp"])
    rate("stocks in the event", ((2, 3, "2"), (3, 4, "3"), (4, inf, "4+")), lambda e: len(e["syms"]))
    rate("group size", ((2, 6, "2-5"), (6, 15, "6-14"), (15, 61, "15-60")), lambda e: e["n"])
    rate("market's typical 120d", ((-inf, 0.1, "<10%"), (0.1, 0.2, "10-20%"), (0.2, 0.35, "20-35%"), (0.35, inf, "35%+")), lambda e: abs(e["base"]))
    if not down:
        for name, a_, b_, syms in EXAMPLES.get(market, []):
            hits = [e for e in events if a_ <= str(D[e["t"]]) <= b_ and len(set(e["syms"]) & set(syms)) >= 2]
            log(f"Pass B example check {name}: " + ("; ".join(f"{D[e['t']]} {e['name']} z {e['z']:.1f} {' '.join(e['syms'][:8])} | off high"
                f" {pct(e['off'])}, prior 6M {pct(e['prior'])}, {e['kp']} on 4x volume, best 120d {pct(e['b120'])} vs typical {pct(e['base'])}"
                for e in hits) if hits else "not found"))
    word = "worst" if down else "best"
    key = (lambda x: x[1] if x[1] is not None else 9) if down else (lambda x: -(x[1] if x[1] is not None else -9))
    for e in strong:
        top = " ".join(f"{s}{'' if v is None else f'({v * 100:+.0f}%)'}" for s, v in sorted(e["each"].items(), key=key)[:10])
        log(f"{tag} {market} {D[e['t']]} | {e['name']} ({e['n']} liquid) z {e['z']:.1f}, {e['kp']} on 4x volume | {top} | before: off high"
            f" {pct(e['off'])}, 6M {pct(e['prior'])} | 60d {pct(e['f60'])}, {word} 120d {pct(e['b120'])}; {e['big50']} of {len(e['syms'])} | typical stock {pct(e['base'])}")
    return events


def direction(market, g, floor, events, down, log, tag):
    """The honest test (8 Dec 2026, his recheck): best / worst close rewards volatile stocks in both directions, so
    here each fired stock's plain 60- and 120-day return is set against liquid stocks of the same volatility (the
    same fifth by 20-day average range) from the same day. Also the same for every single Big Gainers (Losers) day,
    as a control: does a cluster add anything over one stock's big day?"""
    liq = g.TV20 >= g.TV20.dtype.type(floor)
    out = {}
    for k in (60, 120):
        f = np.full(g.C.shape, np.nan, np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            f[:-k] = g.C[k:] / g.C[:-k] - 1
        q = np.full(g.C.shape, -1, np.int8)
        base = np.full((g.n, 5), np.nan)
        for t in range(g.n - k):
            m = liq[t] & np.isfinite(g.ADR[t]) & np.isfinite(f[t])
            if m.sum() < 50:
                continue
            edges = np.nanpercentile(g.ADR[t, m], [20, 40, 60, 80])
            qq = np.searchsorted(edges, g.ADR[t])
            q[t] = np.where(np.isfinite(g.ADR[t]), qq, -1)
            for b in range(5):
                sel = m & (q[t] == b)
                if sel.any():
                    base[t, b] = np.median(f[t, sel])
        out[k] = (f, q, base)
    sign = -1.0 if down else 1.0
    def edge_of(t, js, k):
        f, q, base = out[k]
        vals = [sign * (f[t, j] - base[t, q[t, j]]) for j in js if t + k < g.n and q[t, j] >= 0 and np.isfinite(f[t, j]) and np.isfinite(base[t, q[t, j]])]
        return float(np.median(vals)) if vals else None
    for e in events:
        js = [g.col[s] for s in e["syms"]]
        e["d60"], e["d120"] = edge_of(e["t"], js, 60), edge_of(e["t"], js, 120)
    big = big_days(g, floor, down)
    ctrl = {}
    for k in (60, 120):
        f, q, base = out[k]
        ts, js = np.nonzero(big[:g.n - k] & liq[:g.n - k])
        ok = q[ts, js] >= 0
        ts, js = ts[ok], js[ok]
        v = sign * (f[ts, js] - base[ts, q[ts, js]])
        v = v[np.isfinite(v)]
        ctrl[k] = (float(np.median(v)) if len(v) else float("nan"), float(np.mean(v > 0)) if len(v) else float("nan"), len(v))
    def summ(grp, label):
        d60 = [e["d60"] for e in grp if e["d60"] is not None]; d120 = [e["d120"] for e in grp if e["d120"] is not None]
        if not d60:
            return f"{label}: -"
        return (f"{label}: {len(d60)} events, 60d {np.median(d60) * 100:+.1f} pts ({np.mean(np.array(d60) > 0):.0%} beat),"
                f" 120d {np.median(d120) * 100 if d120 else float('nan'):+.1f} pts ({np.mean(np.array(d120) > 0) if d120 else float('nan'):.0%} beat)")
    word = "fell more than" if down else "beat"
    log(f"DIR {tag} {market}: did the fired stocks {word} same-volatility stocks? (median, points) | " + summ(events, "all events")
        + f" | control, every single {'Big Losers' if down else 'Big Gainers'} day: 60d {ctrl[60][0] * 100:+.1f} pts ({ctrl[60][1]:.0%} beat, n={ctrl[60][2]}),"
        f" 120d {ctrl[120][0] * 100:+.1f} pts ({ctrl[120][1]:.0%} beat)")
    inf = float("inf")
    for label, buckets, fn in (("z", ((3.5, 4, "3.5-4"), (4, 5, "4-5"), (5, 7, "5-7"), (7, inf, "7+")), lambda e: e.get("z")),
                               ("stocks", ((2, 3, "2"), (3, 4, "3"), (4, inf, "4+")), lambda e: len(e["syms"])),
                               ("off 52w high", ((-inf, 0.05, "<5%"), (0.05, 0.15, "5-15%"), (0.15, 0.3, "15-30%"), (0.3, inf, "30%+")), lambda e: e.get("off")),
                               ("prior 6M", ((-inf, 0.1, "<+10%"), (0.1, 0.4, "+10..40%"), (0.4, 1.0, "+40..100%"), (1.0, inf, "100%+")), lambda e: e.get("prior")),
                               ("4x-volume days", ((0, 1, "0"), (1, 2, "1"), (2, inf, "2+")), lambda e: e.get("kp"))):
        parts = []
        for lo, hi, nm in buckets:
            grp = [e for e in events if fn(e) is not None and lo <= fn(e) < hi]
            if grp:
                parts.append(summ(grp, nm))
        log(f"DIR {tag} {market} by {label} | " + " | ".join(parts))
    # the rules his setups point to (tested here, not tuned): ignitions near the high after a good 6 months; for
    # the losers, clusters near the high and clusters after a 100%+ run
    combos = ((("within 5% of high", lambda e: e.get("off") is not None and e["off"] < 0.05),
               ("within 5% of high, 6M up 10%+", lambda e: e.get("off") is not None and e["off"] < 0.05 and (e.get("prior") or -9) >= 0.1),
               ("within 15% of high, 6M up 40%+", lambda e: e.get("off") is not None and e["off"] < 0.15 and (e.get("prior") or -9) >= 0.4),
               ("30%+ under the high", lambda e: e.get("off") is not None and e["off"] >= 0.3))
              if not down else
              (("within 5% of high", lambda e: e.get("off") is not None and e["off"] < 0.05),
               ("6M up 100%+", lambda e: (e.get("prior") or -9) >= 1.0),
               ("6M up 40%+ and within 15% of high", lambda e: (e.get("prior") or -9) >= 0.4 and e.get("off") is not None and e["off"] < 0.15)))
    log(f"DIR {tag} {market} rules | " + " | ".join(summ([e for e in events if fn(e)], nm) for nm, fn in combos))
    by_year = defaultdict(list)
    for e in events:
        if e["d60"] is not None:
            by_year[str(g.days[e["t"]])[:4]].append(e["d60"])
    log(f"DIR {tag} {market} by year (median 60d pts): " + " ".join(f"{y} {np.median(v) * 100:+.0f}" for y, v in sorted(by_year.items())))


def compare(market, g, A, B, down, log):
    """Pass A against pass B: the same move = within 5 trading days and 2+ shared stocks (1 for pairs)."""
    D = np.array(g.days)
    tag = "LOS" if down else "IGN"
    edgeA = lambda e: (e["base"] - e["b120"]) if down else (e["b120"] - e["base"])
    def strong(e):
        return (e["b120"] is not None and np.isfinite(e["base"]) and e["t"] + 60 < g.n
                and edgeA(e) >= (0.15 if down else 0.3) and e["big50"] >= 0.5 * len(e["syms"]))
    sa = [e for e in A if strong(e) and e["s"] >= P["min_s"]]
    sb = [e for e in B if strong(e)]
    def match(e, pool):
        return next((x for x in pool if abs(x["t"] - e["t"]) <= 5 and len(set(x["syms"]) & set(e["syms"])) >= min(2, len(e["syms"]), len(x["syms"]))), None)
    both = [(e, match(e, B)) for e in sa if match(e, B)]
    only_a = [e for e in sa if not match(e, B)]
    only_b = [e for e in sb if not match(e, A)]
    log(f"COMPARE {tag} {market}: strong in A {len(sa)}, strong in B {len(sb)}; A's strong also found by B {len(both)}"
        f" ({len(both) / max(1, len(sa)):.0%}); B's strong not in A at all {len(only_b)}")
    for e, x in both:
        log(f"BOTH {tag} {market} {D[e['start']]}..{D[e['t']]} | A surprise {e['s']:.1f} | B z {x['z']:.1f} {x['name']} | {' '.join(e['syms'][:10])}")
    for e in only_b:
        log(f"BONLY {tag} {market} {D[e['t']]} | z {e['z']:.1f} {e['name']} | {' '.join(e['syms'][:10])} | {'worst' if down else 'best'} 120d {pct(e['b120'])}")


def run(market, prices, rows, themes, divisor, min_value, min_price, log, longd=None, with_old_daily=None):
    if longd and with_old_daily:   # the cached daily candles from 2012 in front, for stocks listed today
        prices = {s: with_old_daily(p, (longd.get(s) or {}).get("d")) for s, p in prices.items()}
    g = Grid(prices, divisor, min_price)
    G = groups(g, rows, themes)
    log(f"Ignition {market}: {len(g.syms)} stocks, {g.n} days ({g.days[0]}..{g.days[-1]}), {len(G)} groups")
    calibrate(market, g, G, min_value, log)
    for down in (False, True):   # gainers, then his next study (8 Dec 2026): Big Losers clusters, tops / further falls
        A = search(market, g, G, min_value, log, down=down)
        B = search_b(market, g, G, min_value, log, down=down)
        compare(market, g, A, B, down, log)
        direction(market, g, min_value, B, down, log, "LOSB" if down else "IGNB")
        # robustness (pass B redone at other thresholds): summary, buckets and example checks only
        for zt in (3.0, 4.5):
            keep = P["z_min"]; P["z_min"] = zt
            quietlog = lambda m, zt=zt: log(f"[z {zt}] {m}") if not re.match(r"(IGNB|LOSB) \w+ \d{4}-", m) else None
            search_b(market, g, G, min_value, quietlog, down=down)
            P["z_min"] = keep


def _ext_day(g, j, t, k=120, down=False):
    """Index of the best (worst) close within k days after t, for the chart's marker."""
    e = min(g.n, t + 1 + k)
    seg = g.C[t + 1:e, j]
    if not len(seg) or np.all(np.isnan(seg)):
        return None
    return t + 1 + int(np.nanargmin(seg) if down else np.nanargmax(seg))


def for_app(market, prices, rows, themes, divisor, min_value, min_price, log, longd=None, with_old_daily=None, recent=120, fixes=None):
    """Theme Ignitions tab (his ask, 8 Dec 2026: "I want to see the charts of the examples"): pass B's strong events,
    his own examples (pass A where pass B misses one) and every event of the last `recent` trading days, for
    gainers and for Big Losers clusters. Each fired stock carries its best (worst) close within 120 days and its day."""
    if longd and with_old_daily:
        prices = {s: with_old_daily(p, (longd.get(s) or {}).get("d")) for s, p in prices.items()}
    g = Grid(prices, divisor, min_price)
    G = groups(g, rows, themes)
    D = [str(x) for x in np.array(g.days, dtype="datetime64[D]")]
    mute = lambda m: None
    out = {"gain": 50, "edge": 30, "days": 120, "up": [], "down": [], "syms": set()}
    for down in (False, True):
        B = search_b(market, g, G, min_value, mute, down=down)
        edge = (lambda e: e["base"] - e["b120"]) if down else (lambda e: e["b120"] - e["base"])
        judged = lambda e: e["b120"] is not None and e["t"] + 60 < g.n and np.isfinite(e["base"])
        strong = lambda e: judged(e) and edge(e) >= (0.15 if down else 0.3) and e["big50"] >= 0.5 * len(e["syms"])
        ex = {}
        if not down:
            A = None
            for name, a_, b_, syms in EXAMPLES.get(market, []):
                hits = [e for e in B if a_ <= D[e["t"]] <= b_ and len(set(e["syms"]) & set(syms)) >= 2]
                if not hits:   # SMCI / NVDA / DELL 8 Jan 2024 is found only by pass A
                    A = A if A is not None else search(market, g, G, min_value, mute, down=False)
                    for e in A:
                        if a_ <= D[e["t"]] <= b_ and len(set(e["syms"]) & set(syms)) >= 2:
                            e = dict(e, name=e["groups"][0][1], n=e["groups"][0][2], z=None, passa=True)
                            B.append(e); hits.append(e)
                for e in hits:
                    ex[id(e)] = name
            try:
                B = apply_fixes(g, G, D, B, fixes, min_value, log, market)
            except Exception as err:   # never lose the tab over a bad correction
                log(f"Ignitions {market}: his corrections skipped ({type(err).__name__}: {err})")
        pct_ = lambda x: None if x is None or not np.isfinite(x) else int(round(float(x) * 100))
        for e in sorted(B, key=lambda e: e["t"]):
            st = strong(e)
            if not (st or id(e) in ex or e["t"] >= g.n - recent or e.get("his")):
                continue
            t = e["t"]
            stocks = []
            for s in e["syms"]:
                j = g.col[s]
                k = _ext_day(g, j, t, down=down)
                stocks.append([s, pct_(e["each"].get(s)), D[k] if k is not None and k > t else None])
                out["syms"].add(s)
            stocks.sort(key=lambda x: (x[1] if x[1] is not None else (9e9 if down else -9e9)) * (1 if down else -1))
            out["down" if down else "up"].append(dict(
                d=D[t], a=D[max(0, t - 126)], g=e["name"], n=int(e["n"]), z=None if e.get("z") is None else round(float(e["z"]), 1),
                kp=int(e["kp"]), off=pct_(e["off"]), pr=pct_(e["prior"]), f60=pct_(e["f60"]) if judged(e) else None,
                b=pct_(e["b120"]) if judged(e) else None, base=pct_(e["base"]) if judged(e) else None,
                st=stocks, s=1 if st else 0, j=1 if judged(e) else 0, ex=ex.get(id(e)), pa=1 if e.get("passa") else 0,
                r=1 if t >= g.n - recent else 0, **({"hf": 1, "kg": e["k0"][0], "kd": e["k0"][1], "hk": e.get("hk", 0)} if e.get("his") else {})))
    log(f"Ignitions tab {market}: {len(out['up'])} ignitions ({sum(x['s'] for x in out['up'])} strong,"
        f" {sum(1 for x in out['up'] if x['ex'])} of your examples), {len(out['down'])} losers clusters"
        f" ({sum(x['s'] for x in out['down'])} strong); last {recent} days: {sum(1 for x in out['up'] if x['d'] >= D[g.n - recent])} / "
        f"{sum(1 for x in out['down'] if x['d'] >= D[g.n - recent])}")
    return out
