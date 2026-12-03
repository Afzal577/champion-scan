"""Afzal's A+ setup (learned from his 17 examples, 3 Dec 2026; notes in the project doc
claude/champion-scan/aplus-setup.md).

A strong stock that has made a big move pauses below its high, the swings get quieter, and price
comes back to rest on the SMA 20 (or SMA 50). The day scanned is the quiet candle before the entry;
the entry is the next day's move above that candle's high, the stop the recent swing low.

Few hard rules (a broad list), then a 0-100 rating against his examples:
  1  A+ candidate    2  Possible    3  Not A+
Market / index conditions are deliberately ignored.
"""
import numpy as np

HARD = dict(
    adv=0.40,        # prior advance: 120-day high at least 40% above the 250-day low
    s50=-0.02,       # close no more than 2% under the SMA 50 ...
    top_lo=-0.40,    # pause: close 3-40% under the 60-day high
    top_hi=-0.03,
    s20_lo=-0.06,    # on the averages: close -6%..+11% from the SMA 20 ...
    s20_hi=0.11,
    s50_lo=-0.04,    # ... or -4%..+6% from the SMA 50
    s50_hi=0.06,
    red=1.5,         # none of the last 3 candles a red candle bigger than 1.5x the normal daily range
)
A_PLUS, POSSIBLE = 80, 65          # rating cut-offs (first guess; set from the list sizes and his marks)
MIN_BARS = 100                     # young listings (OKLO, SNDK) count once they have 100 bars
EXAMPLES = {
    "in": [("HEROMOTOCO", "2023-11-13"), ("OFSS", "2024-01-11"), ("INOXWIND", "2023-11-03"),
           ("INOXGREEN", "2023-12-01"), ("SJVN", "2023-08-25")],
    "us": [("SMCI", "2024-01-03"), ("RKLB", "2025-09-30"), ("OKLO", "2025-01-14"), ("SNDK", "2025-12-31")],
}
# reason flags shown on the page (bit: text); positives below 16, negatives from 16
REASONS = {
    0: "big prior move", 1: "strong 9-12 months", 2: "quiet last candle", 3: "volume favours rallies",
    4: "averages bunched", 5: "range tightening", 6: "selling dried up", 7: "on the SMA 20",
    16: "last candle wide", 17: "heavy volume on pullbacks", 18: "weak 9-12 months", 19: "stretched above SMA 20",
    20: "SMA 150 not rising", 21: "wicky base", 22: "red candle just before", 23: "small prior move",
}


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


def _lin(x, bad, good):
    """0 at `bad`, 1 at `good`, linear in between (either direction)."""
    if not np.isfinite(x):
        return 0.5
    return float(np.clip((x - bad) / (good - bad), 0.0, 1.0))


def arrays(o, h, l, c, v):
    o, h, l, c, v = (np.asarray(x, float) for x in (o, h, l, c, v))
    h = np.maximum(h, np.maximum(o, c))
    l = np.minimum(l, np.minimum(o, c))
    pc = _shift(c)
    tr = np.maximum(h, np.where(np.isfinite(pc), pc, h)) - np.minimum(l, np.where(np.isfinite(pc), pc, l))
    f = dict(o=o, h=h, l=l, c=c, v=v, pc=pc,
             s20=_sma(c, 20), s30=_sma(c, 30), s50=_sma(c, 50), s150=_sma(c, 150),
             atr=_shift(_roll(tr, 20, np.mean)),                  # normal daily range, the 20 days before
             va=_shift(_roll(v, 50, np.mean)))
    f["red"] = (c < o) | (c < pc)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["rr"] = (h - l) / f["atr"]
        hmax, lmin = _roll(h, 120, np.max), _roll(l, 250, np.min)
        k = min(len(h), 120); hmax[:k - 1] = np.maximum.accumulate(h)[:k - 1]
        k = min(len(l), 250); lmin[:k - 1] = np.minimum.accumulate(l)[:k - 1]
        f["adv"] = hmax / lmin - 1
        f["top"] = c / _roll(h, 60, np.max) - 1
        f["d20"] = c / f["s20"] - 1
        f["d50"] = c / f["s50"] - 1
    return f


def candidates(f):
    """Hard rules only. Boolean per bar."""
    P = HARD
    c = f["c"]
    big_red = f["red"] & (f["rr"] > P["red"])
    recent_big_red = _roll(big_red.astype(float), 3, np.max) > 0
    with np.errstate(invalid="ignore"):
        near = ((f["d20"] >= P["s20_lo"]) & (f["d20"] <= P["s20_hi"])) | ((f["d50"] >= P["s50_lo"]) & (f["d50"] <= P["s50_hi"]))
        above150 = np.where(np.isfinite(f["s150"]), c > f["s150"], True)     # young listings: no SMA 150 yet
        ok = ((f["adv"] >= P["adv"]) & (c >= f["s50"] * (1 + P["s50"])) & above150
              & (f["top"] >= P["top_lo"]) & (f["top"] <= P["top_hi"]) & near & ~recent_big_red & (f["atr"] > 0))
    ok &= np.isfinite(f["s50"]) & np.isfinite(f["atr"])
    ok[:MIN_BARS] = False
    return ok


def _legs(C, a, thr=1.5):
    """Zigzag pivots on closes: swings of at least thr x the normal daily range."""
    piv, ext, dr = [0], 0, 0
    for i in range(1, len(C)):
        if dr == 1 and C[i] >= C[ext]:
            ext = i; continue
        if dr == -1 and C[i] <= C[ext]:
            ext = i; continue
        if dr == 0:
            if C[i] - C[0] >= thr * a:
                dr, ext = 1, i
            elif C[0] - C[i] >= thr * a:
                dr, ext = -1, i
            continue
        if dr == 1 and C[ext] - C[i] >= thr * a:
            piv.append(ext); dr, ext = -1, i
        elif dr == -1 and C[i] - C[ext] >= thr * a:
            piv.append(ext); dr, ext = 1, i
    piv.append(ext if ext != piv[-1] else len(C) - 1)
    return piv


def score(f, b, detail=False):
    """Rating 0-100 and reason flags for a candidate on bar b (detail: also each part's 0-1 score)."""
    o, h, l, c, v, s20, s30, s50, s150, atr = (f[k] for k in ("o", "h", "l", "c", "v", "s20", "s30", "s50", "s150", "atr"))
    a = atr[b]
    parts, bits = [], 0

    names = ["prior move", "9-12 month strength", "SMA 150 rising", "on the averages", "averages bunched",
             "quiet last candle", "last red 3+ days back", "below that red candle's high", "volume on rallies vs pullbacks",
             "range tightening", "higher lows", "strong green candle with volume", "few wicks"]

    def add(w, s, pos=None, neg=None, lo=0.34, hi=0.75):
        nonlocal bits
        parts.append((w, s))
        if pos is not None and s >= hi:
            bits |= 1 << pos
        if neg is not None and s <= lo:
            bits |= 1 << neg

    # prior move and long-term strength
    add(1.0, _lin(np.log1p(f["adv"][b]), np.log1p(0.4), np.log1p(3.0)), 0, 23, lo=0.15, hi=0.8)
    r9 = c[b] / c[b - 189] - 1 if b >= 189 else np.nan
    r12 = c[b] / c[b - 252] - 1 if b >= 252 else np.nan
    rr = np.nanmean([r9, r12]) if np.isfinite(r9) or np.isfinite(r12) else np.nan
    add(1.5, _lin(rr, 0.0, 0.8), 1, 18, lo=0.2, hi=0.75)
    add(0.5, (1.0 if s150[b] > s150[b - 20] else 0.0) if np.isfinite(s150[b - 20]) else 0.5, None, 20, lo=0.0)
    # location on the averages
    d20, d50 = f["d20"][b], f["d50"][b]
    loc = 1.0 if -0.02 <= d20 <= 0.05 else (0.8 if -0.02 <= d50 <= 0.04 else (0.3 if d20 > 0.05 else 0.5))
    add(1.0, loc, 7, None, hi=1.0)
    if d20 > 0.07:
        bits |= 1 << 19
    spread = (np.nanmax([s20[b], s30[b], s50[b]]) - np.nanmin([s20[b], s30[b], s50[b]])) / c[b]
    add(0.5, 1.0 if spread <= 0.06 else (0.6 if spread <= 0.12 else 0.3), 4, None, hi=1.0)
    # the last candle: quiet, low volume
    q = _lin(f["rr"][b], 1.2, 0.7)
    vq = 1.0 if f["va"][b] > 0 and v[b] < f["va"][b] else 0.3
    add(1.5, 0.65 * q + 0.35 * vq, 2, 16, lo=0.3, hi=0.75)
    # the last real selling: biggest red candle of the last 10 bars, at least 3 bars back
    w = range(b - 9, b + 1)
    reds = [(f["rr"][i], i) for i in w if f["red"][i] and np.isfinite(f["rr"][i])]
    if reds:
        sz, ir = max(reds)
        t = 1.0 if b - ir >= 3 else (0.6 if sz <= 1.35 else 0.2)
        add(1.0, t, 6, 22, lo=0.2, hi=1.0)
        add(0.5, 1.0 if c[b] < h[ir] else 0.5)
    else:
        add(1.0, 0.8)
        add(0.5, 0.5)
    # the base: from the pause's peak close (at least the last 31 bars)
    s0 = max(0, b - 119)
    pk = s0 + int(np.argmax(c[s0:b + 1]))
    p0 = pk if b - pk >= 15 else max(0, b - 30)
    O, H, L, C, V = o[p0:b + 1], h[p0:b + 1], l[p0:b + 1], c[p0:b + 1], v[p0:b + 1]
    piv = _legs(C, a)
    uv, dv = [], []
    for x, y in zip(piv[:-1], piv[1:]):
        if y > x:
            (uv if C[y] > C[x] else dv).append(np.mean(V[x + 1:y + 1]))
    vr = np.mean(uv) / np.mean(dv) if uv and dv and np.mean(dv) > 0 else np.nan
    add(1.5, _lin(vr, 0.9, 1.3), 3, 17, lo=0.2, hi=0.75)
    r10 = h[b - 9:b + 1].max() / l[b - 9:b + 1].min() - 1
    rp = h[p0:b - 9].max() / l[p0:b - 9].min() - 1 if b - 9 > p0 + 2 else np.nan
    add(0.5, _lin(r10 / rp if np.isfinite(rp) and rp > 0 else np.nan, 1.0, 0.6), 5, None, hi=0.75)
    add(0.3, 1.0 if l[b - 4:b + 1].min() > l[b - 14:b - 4].min() else 0.0)
    rng = np.maximum(H - L, 1e-12)
    va = f["va"][p0:b + 1]
    strong = (C > O) & ((C - L) / rng >= 0.7) & ((H - L) >= 1.3 * a) & (V >= 1.5 * va)
    add(0.5, 1.0 if strong.any() else 0.0)
    add(0.3, _lin(np.mean(np.abs(C - O) / rng < 0.35), 0.5, 0.3), None, 21, lo=0.2)
    tw = sum(w for w, _ in parts)
    sc = int(round(100 * sum(w * s for w, s in parts) / tw))
    if detail:
        return sc, bits, {nm: s for nm, (w, s) in zip(names, parts)}
    return sc, bits


def label(sc):
    return 1 if sc >= A_PLUS else (2 if sc >= POSSIBLE else 3)


def trade(f, b, wait=3, cap=250):
    """Entry: within `wait` days, a move above the previous candle's high (filled at that high, or the open
    if it gaps over). Stop: the low of the candle before the entry (filled at the stop, or the open if it gaps
    under). Exit: first close below the SMA 30 (Afzal's first exit rule). Ratios only."""
    o, h, l, c, s30 = f["o"], f["h"], f["l"], f["c"], f["s30"]
    n = len(c)
    for e in range(b + 1, min(b + 1 + wait, n)):
        trig, stop = h[e - 1], l[e - 1]
        if h[e] > trig:
            px = max(o[e], trig)
            if px <= stop:
                return None
            if l[e] <= stop:      # stopped the same day
                return dict(ret=stop / px - 1, r=-1.0, held=0, risk=1 - stop / px)
            for k in range(e + 1, min(e + cap, n)):
                if l[k] <= stop:
                    out = min(o[k], stop)
                    return dict(ret=out / px - 1, r=(out / px - 1) / (1 - stop / px), held=k - e, risk=1 - stop / px)
                if np.isfinite(s30[k]) and c[k] < s30[k]:
                    return dict(ret=c[k] / px - 1, r=(c[k] / px - 1) / (1 - stop / px), held=k - e, risk=1 - stop / px)
            return None   # still open
        if l[e] < l[b] * 0.97:
            return None   # broke down before triggering
    return None


def run(prices, days, syms, snaps):
    """Scan every shown stock on every history day. Adds snaps[t]["g"] = [[j, label, score, reasons]] and
    returns (latest {symbol: (label, score, reasons)}, stats for the log)."""
    day64 = np.array(days, dtype="datetime64[D]")
    T, N = len(days), len(syms)
    shown = np.zeros((T, N), bool)
    for t, x in enumerate(snaps):
        shown[t, x["i"]] = True
    g = [[] for _ in range(T)]
    trades = {1: [], 2: [], 3: []}
    base = []
    feats = {}
    for j in np.flatnonzero(shown.any(0)):
        pr = prices.get(syms[j])
        if not pr or len(pr["close"]) < MIN_BARS + 5:
            continue
        f = arrays(pr["open"], pr["high"], pr["low"], pr["close"], pr["volume"])
        cand = candidates(f)
        d64 = np.array(pr["dates"], dtype="datetime64[D]")
        k = np.searchsorted(d64, day64)
        kc = np.clip(k, 0, len(d64) - 1)
        ok = (k < len(d64)) & (d64[kc] == day64) & shown[:, j]
        last_ep = -99
        for t in np.flatnonzero(ok):
            b = kc[t]
            if t % 25 == j % 25 and b >= MIN_BARS:          # baseline: any shown day, same entry and exits
                tb = trade(f, b)
                if tb:
                    base.append(tb)
            if not cand[b]:
                continue
            sc, bits = score(f, b)
            lb = label(sc)
            g[t].append([int(j), lb, sc, bits])
            if b - last_ep > 10:                         # one trade per episode (first candidate day)
                tr = trade(f, b)
                if tr:
                    tr["lb"] = lb
                    trades[lb].append(tr)
            last_ep = b
        feats[syms[j]] = (f, d64)
    for t in range(T):
        snaps[t]["g"] = g[t]
    latest = {syms[j]: (lb, sc, bits) for j, lb, sc, bits in (g[-1] if T else [])}
    return latest, dict(g=g, trades=trades, base=base, feats=feats, syms=syms)


def _summ(rows):
    if not rows:
        return "none"
    a = lambda k: np.array([r[k] for r in rows], float)
    ret, R = a("ret"), a("r")
    win, loss = ret[ret > 0], ret[ret <= 0]
    pf = win.sum() / -loss.sum() if loss.sum() < 0 else float("inf")
    return (f"n {len(rows)} | win {np.mean(ret > 0) * 100:.0f}% | avg {ret.mean() * 100:+.1f}% med {np.median(ret) * 100:+.1f}% | "
            f"avg win {win.mean() * 100 if len(win) else 0:+.1f}% avg loss {loss.mean() * 100 if len(loss) else 0:+.1f}% | "
            f"PF {pf:.2f} | avg R {R.mean():+.2f} | risk med {np.median(a('risk')) * 100:.1f}% | held med {np.median(a('held')):.0f}d")


def report(stats, days, market, log, latest=None):
    g = stats["g"]
    T = len(days)
    n = np.array([len(x) for x in g]); na = np.array([sum(1 for y in x if y[1] == 1) for x in g])
    npos = np.array([sum(1 for y in x if y[1] == 2) for x in g])
    s = slice(260 if T > 400 else 0, T)
    log(f"A+ scan per day since {days[s][0] if T else '-'}: list median {np.median(n[s]):.0f} (p90 {np.percentile(n[s], 90):.0f}), "
        f"A+ median {np.median(na[s]):.0f} (p90 {np.percentile(na[s], 90):.0f}, days with none {np.mean(na[s] == 0) * 100:.0f}%), "
        f"Possible median {np.median(npos[s]):.0f}")
    allsc = np.array([y[2] for x in g[s] for y in x])
    if len(allsc):
        log(f"A+ scan scores: p50 {np.percentile(allsc, 50):.0f} p75 {np.percentile(allsc, 75):.0f} p90 {np.percentile(allsc, 90):.0f} "
            f"p95 {np.percentile(allsc, 95):.0f} p98 {np.percentile(allsc, 98):.0f}")
    weeks = max(1, (T - s.start) / 5)
    log(f"A+ episodes per week (new names): {sum(len(v) for k, v in stats['trades'].items() if k == 1) / weeks:.1f}")
    # his examples in this market
    for sym, day in EXAMPLES.get(market, []):
        fd = stats["feats"].get(sym)
        if not fd:
            log(f"  example {sym} {day}: not on the shown list")
            continue
        f, d64 = fd
        b = int(np.searchsorted(d64, np.datetime64(day)))
        hits = []
        cand = candidates(f)
        for k in range(b - 3, b + 4):
            if 0 <= k < len(f["c"]) and cand[k]:
                sc, bits = score(f, k)
                hits.append(f"{str(d64[k])}:{'A+' if label(sc) == 1 else 'Possible' if label(sc) == 2 else 'Not'}({sc})")
        log(f"  example {sym} {day}: {' '.join(hits) if hits else 'NOT on the list within 3 days'}")
    for lb, name in ((1, "A+"), (2, "Possible"), (3, "Not A+")):
        log(f"  trades {name:8s} {_summ(stats['trades'][lb])}")
    log(f"  trades any day  {_summ(stats['base'])}")
    if latest:
        aplus = sorted((sy for sy, v in latest.items() if v[0] == 1), key=lambda sy: -latest[sy][1])
        log(f"  A+ today ({len(aplus)}): {' '.join(aplus[:40])}")


def review_sample(stats, days, per_label=50, fwd=60, seed=20261203):
    """About 150 past list entries for Afzal to mark: one random day per episode (a run of list days of the same
    stock with gaps of at most 5 days), 50 of each of my ratings, at most 2 per stock, random order, and only days
    at least `fwd` trading days old so the outcome is known. Items: [symbol, day, "label:score"]."""
    rng = np.random.default_rng(seed)
    g, syms = stats["g"], stats["syms"]
    T = len(days)
    runs = {}
    for t in range(max(0, T - 900), T - fwd):
        for j, lb, sc, bits in g[t]:
            runs.setdefault(j, []).append((t, lb, sc))
    eps = {1: [], 2: [], 3: []}
    for j, xs in runs.items():
        cur = [xs[0]]
        for x in xs[1:]:
            if x[0] - cur[-1][0] <= 5:
                cur.append(x)
            else:
                pick = cur[rng.integers(len(cur))]; eps[pick[1]].append((j, pick)); cur = [x]
        pick = cur[rng.integers(len(cur))]; eps[pick[1]].append((j, pick))
    out, per = [], {}
    for lb in (1, 2, 3):
        pool = eps[lb]
        got = 0
        for i in rng.permutation(len(pool)):
            j, (t, _, sc) = pool[i]
            if per.get(j, 0) >= 2:
                continue
            per[j] = per.get(j, 0) + 1
            out.append([syms[j], days[t], f"{lb}:{sc}"])
            got += 1
            if got >= per_label:
                break
    return [out[i] for i in rng.permutation(len(out))]


def feedback_report(stats, review, fb, log):
    """Compare Afzal's A+ marks with my ratings: rating mix, trade outcomes, and each rating part."""
    marks = {(x["s"], x["d"]) for x in fb.get("marked", []) if x.get("m") in ("A+", "star", 1)}
    seen = int(fb.get("seen") or len(review["items"]))
    rows = []
    for sym, day, tag in review["items"][:seen]:
        fd = stats["feats"].get(sym)
        if not fd:
            continue
        f, d64 = fd
        b = int(np.searchsorted(d64, np.datetime64(day)))
        if b >= len(d64) or str(d64[b]) != day:
            continue
        sc, bits, parts = score(f, b, detail=True)
        rows.append(dict(a=(sym, day) in marks, lb=int(tag.split(":")[0]), sc=sc, parts=parts, tr=trade(f, b), sym=sym, day=day))
    A = [r for r in rows if r["a"]]
    R = [r for r in rows if not r["a"]]
    log(f"Feedback {review['id']}: his A+ {len(A)} of {len(rows)} seen")
    for lb, name in ((1, "A+"), (2, "Possible"), (3, "Not A+")):
        k = sum(1 for r in rows if r["lb"] == lb); ka = sum(1 for r in A if r["lb"] == lb)
        log(f"  my {name:8s}: {k} shown, he marked {ka} A+ ({ka / max(k, 1) * 100:.0f}%)")
    if A and R:
        log(f"  my score: his A+ median {np.median([r['sc'] for r in A]):.0f} | rest median {np.median([r['sc'] for r in R]):.0f}")
        for nm in A[0]["parts"]:
            va = np.array([r["parts"][nm] for r in A]); vr = np.array([r["parts"][nm] for r in R])
            log(f"  part {nm:32s}: his A+ avg {va.mean():.2f} | rest avg {vr.mean():.2f} | diff {va.mean() - vr.mean():+.2f}")
    log(f"  trades his A+ : {_summ([r['tr'] for r in A if r['tr']])}")
    log(f"  trades the rest: {_summ([r['tr'] for r in R if r['tr']])}")
    for lb, name in ((1, "A+"), (2, "Possible"), (3, "Not A+")):
        log(f"  trades my {name:8s}: {_summ([r['tr'] for r in rows if r['tr'] and r['lb'] == lb])}")
    for r in A:
        log(f"  his A+: {r['sym']} {r['day']} (my {r['sc']})")
