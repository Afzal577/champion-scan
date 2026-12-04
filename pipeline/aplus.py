"""Afzal's A+ setup (learned from his examples, 3 Dec 2026; notes in the project doc
claude/champion-scan/aplus-setup.md).

A strong stock that has made a big move builds a base: it pulls back from the high that ended the advance,
the swings get quieter, and price comes back to rest on the SMA 20. Big players leave a volume footprint.
The day scanned is the quiet candle before the entry; the entry is the next day's move above that candle's
high, the stop the low of the candle before the entry.

Distances are measured in the stock's own daily range (average true range of the last 20 days, % of price),
so a calm stock and a wild one are judged alike.

Hard rules (all must pass to be listed):
  1 prior advance       120-day high at least 40% above the 250-day low
  2 a base              base_start() finds one; the advance before it is at least 25 daily ranges and
                        the base gives back at most 35% of it (log scale)
  3 trend intact        close above the SMA 150, no more than 2% under the SMA 50
  4 on the SMA 20       close within 1 daily range of the SMA 20, 1-4 daily ranges under the 60-day high
  5 no big red candle   in the last 3 bars (range over 1.5x normal)
  6 volume footprint    money flow up 1.5x, or 4 accumulation days, or an 8x up/gap day, in the last
                        6 months or over the prior advance + base (from the low before the base start);
                        a stock that passes 1-5 but not 6 is listed as Not A+ ("no volume footprint")
Then a 0-100 rating against his examples:  1 A+ candidate   2 Possible   3 Not A+
Market / index conditions are deliberately ignored.
"""
import numpy as np

HARD = dict(
    adv=0.40,        # prior advance: 120-day high at least 40% above the 250-day low
    s50=-0.02,       # close no more than 2% under the SMA 50
    s20=1.0,         # close within 1 daily range of the SMA 20
    top_lo=1.0,      # 1-4 daily ranges under the 60-day high
    top_hi=4.0,
    red=1.5,         # none of the last 3 candles a red candle bigger than 1.5x the normal daily range
)
BASE = dict(
    adv=0.25,        # the base-start high came after a rise of at least 25%
    drop=1.75,       # the top ends at the first close 1.75 daily ranges under the running high ...
    drop_cap=0.10,   # ... (never more than 10% needed)
    tol=3.0,         # later in the base price may rise up to 3 daily ranges above the base-start high
    below150=5,      # at most 5 closes under the SMA 150 inside the base
    look=250,
)
FOOT = dict(mf=1.5, acc=4, acc_x=2.5, big=8.0)   # volume footprint (any one)
ADV = dict(min_units=25.0, full_units=50.0, max_giveback=0.35)   # advance before the base (Afzal, 4 Dec 2026)
A_PLUS, POSSIBLE = 80, 65          # rating cut-offs (set from the examples and list sizes; tuned by his marks)
MIN_BARS = 100                     # young listings (OKLO, SNDK) count once they have 100 bars
EXAMPLES = {
    "in": [("OFSS", "2024-01-11"), ("INOXWIND", "2023-11-03"), ("INOXGREEN", "2023-12-01"), ("SJVN", "2023-08-25")],
    "us": [("SMCI", "2024-01-03"), ("RKLB", "2025-09-30"), ("OKLO", "2025-01-14"), ("SNDK", "2025-12-31"),
           ("KOD", "2026-11-20")],
}
# reason flags shown on the page (bit: text); positives below 16, negatives from 16
REASONS = {
    0: "big advance", 2: "quiet last candle", 3: "strong volume footprint",
    4: "inverse H&S / rounding bottom", 5: "range tightening", 6: "selling dried up", 7: "on the SMA 20",
    16: "last candle wide", 17: "no volume footprint", 19: "off the SMA 20",
    20: "SMA 150 not rising", 22: "red candle just before", 23: "modest advance",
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
    ph = _shift(h)
    tr = np.maximum(h, np.where(np.isfinite(pc), pc, h)) - np.minimum(l, np.where(np.isfinite(pc), pc, l))
    f = dict(o=o, h=h, l=l, c=c, v=v, pc=pc,
             s20=_sma(c, 20), s30=_sma(c, 30), s50=_sma(c, 50), s150=_sma(c, 150),
             atr=_shift(_roll(tr, 20, np.mean)),                  # normal daily range, the 20 days before
             va=_shift(_roll(v, 50, np.mean)))
    f["red"] = (c < o) | (c < pc)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["trp"] = tr / c                                         # true range, % of price
        f["rp"] = _shift(_roll(f["trp"], 20, np.mean))            # normal daily range %, the 20 days before
        f["rr"] = (h - l) / f["atr"]
        hmax, lmin = _roll(h, 120, np.max), _roll(l, 250, np.min)
        k = min(len(h), 120); hmax[:k - 1] = np.maximum.accumulate(h)[:k - 1]
        k = min(len(l), 250); lmin[:k - 1] = np.minimum.accumulate(l)[:k - 1]
        f["adv"] = hmax / lmin - 1
        f["top"] = (1 - c / _roll(h, 60, np.max)) / f["rp"]       # daily ranges under the 60-day high
        f["d20"] = (c / f["s20"] - 1) / f["rp"]                   # daily ranges from the SMA 20
        f["d50"] = c / f["s50"] - 1
        # volume footprint
        sp = v / f["va"]                                          # day volume vs its prior 50-day average
        up = (c >= pc) | (o > ph)                                 # up close, or a gap up
        upper = (c - l) >= 0.5 * np.maximum(h - l, 1e-12)
        val = c * v
        old = _shift(_roll(val, 101, np.mean), 119)               # traded value 5-9 months ago
        f["mf"] = _roll(val, 50, np.mean) / old                   # money flow now vs then
        f["acc"] = _roll(((sp >= FOOT["acc_x"]) & up & upper).astype(float), 120, np.sum)
        f["big"] = _roll(np.where(up & np.isfinite(sp), sp, 0.0), 120, np.max)
        for k in ("acc", "big"):                                   # young listings: what they have
            x = f[k]; n = min(len(x), 119)
            if n > 50:
                y = ((sp >= FOOT["acc_x"]) & up & upper).astype(float) if k == "acc" else np.where(up & np.isfinite(sp), sp, 0.0)
                x[50:n] = (np.cumsum(y) if k == "acc" else np.maximum.accumulate(y))[50:n]
    f["foot"] = (np.nan_to_num(f["mf"]) >= FOOT["mf"]) | (f["acc"] >= FOOT["acc"]) | (f["big"] >= FOOT["big"])
    return f


def candidates(f):
    """Hard rules 1, 3, 4, 5 (vectorised). Rule 2 (the base) is checked per bar in rate()."""
    P = HARD
    c = f["c"]
    big_red = f["red"] & (f["rr"] > P["red"])
    recent_big_red = _roll(big_red.astype(float), 3, np.max) > 0
    with np.errstate(invalid="ignore"):
        above150 = np.where(np.isfinite(f["s150"]), c > f["s150"], True)     # young listings: no SMA 150 yet
        ok = ((f["adv"] >= P["adv"]) & (c >= f["s50"] * (1 + P["s50"])) & above150
              & (np.abs(f["d20"]) <= P["s20"]) & (f["top"] >= P["top_lo"]) & (f["top"] <= P["top_hi"])
              & ~recent_big_red & (f["atr"] > 0))
    ok &= np.isfinite(f["s50"]) & np.isfinite(f["atr"]) & np.isfinite(f["rp"])
    ok[:MIN_BARS] = False
    return ok


def _tops(f):
    """Per stock, once: every local high that came after a 25% rise, with the top it grows into and the bar
    where that top ends (first close 1.75 daily ranges / at most 10% under the running high)."""
    if "_tops" in f:
        return f["_tops"]
    P = BASE
    h, l, c = f["h"], f["l"], f["c"]
    n = len(c)
    rp = _roll(f["trp"], 20, np.nanmean)                      # daily range % of the 20 bars ending at each bar
    rp[:19] = np.nanmean(f["trp"][:20]) if n else np.nan
    need = np.minimum(P["drop_cap"], P["drop"] * rp)           # pullback that ends a top made at each bar
    lmin = _roll(l, 121, np.min)
    lmin[:min(n, 120)] = np.minimum.accumulate(l)[:min(n, 120)]
    hwin = np.array([h[max(0, k - 10):k + 6].max() for k in range(n)]) if n else h
    out = []
    for k in np.flatnonzero((h >= hwin) & (lmin <= h / (1 + P["adv"]))):
        if k < 20 or k >= n - 5:
            continue
        H = h[k:k + 600]
        run = np.maximum.accumulate(H)
        top = np.maximum.accumulate(np.where(H >= run, np.arange(len(H)), 0))
        hit = np.flatnonzero(c[k:k + 600] <= run * (1 - need[k + top]))
        if len(hit):
            e = hit[0]
            out.append((int(k), int(k + top[e]), int(k + e), float(rp[k + top[e]])))
    with np.errstate(invalid="ignore"):
        f["_below"] = np.concatenate([[0], np.cumsum(c < f["s150"])])
    f["_tops"] = out
    return out


def base_start(f, b, look=None, below150=None):
    """The candle that made the high after the prior advance (Afzal: "the candle that made the high after the
    prior advance, and then the stock pulls back in the base building"). Matches 16 of his 17 dates
    (INOXWIND one day early: 8 vs 9 Aug 2023, the two highs 57.08 / 57.05).
    The earliest local high after a rise of at least 25% whose top ends with a close 1.75 daily ranges
    (at most 10%) under the running high; the base start is the highest high of that top. Later the base
    may rise up to 3 daily ranges above it, and closes at most 5 times under the SMA 150."""
    P = BASE
    look = P["look"] if look is None else look
    lim150 = P["below150"] if below150 is None else below150
    h = f["h"]
    tops = _tops(f)
    below = f["_below"]
    for k, top, end, r in tops:
        if k < max(20, b - look):
            continue
        if k >= b - 4:
            break
        if end > b or b - top < 5:
            continue
        if h[top + 1:b + 1].max() > h[top] * (1 + P["tol"] * r):
            continue
        if lim150 >= 0 and below[b + 1] - below[top] > lim150:
            continue
        return top
    return None


def _pattern(c, p0, b, rp):
    """Inverse head and shoulders or rounding bottom on the closes of the base (p0..b). 0-1."""
    C = c[p0:b + 1]
    n = len(C)
    if n < 12:
        return 0.0
    px = C[-1] * rp
    # swing lows on closes (lowest within 3 bars each side)
    lows = [i for i in range(0, n - 2) if C[i] == C[max(0, i - 3):i + 4].min()]
    for hi in range(len(lows)):
        H = lows[hi]
        for a in lows[:hi]:
            for z in lows[hi + 1:]:
                if not (C[a] > C[H] and C[z] > C[H]):
                    continue
                if max(C[a], C[z]) - C[H] > 3 * px or abs(C[a] - C[z]) > 2 * px:
                    continue          # shoulders near the head and near each other
                neck = max(C[a:H].max(), C[H:z].max())
                if neck - C[H] < 1.0 * px:
                    continue          # a real rally between the lows
                if z >= n - 30 and C[z:].max() >= neck - 0.5 * px:
                    return 1.0        # right shoulder recent, price back at / above the neckline
    lo = int(np.argmin(C))
    if 0.25 * n <= lo <= 0.75 * n and n >= 20:
        x = np.arange(lo, n)
        if len(x) >= 6 and np.polyfit(x, C[lo:], 1)[0] > 0 and C[-1] - C[lo] >= 1.5 * px:
            return 0.7                # rounding bottom: low in the middle, rising since
    return 0.0


def _foot_run(f, b, p0, look=120, pre=100):
    """Volume footprint over the prior advance and the base: from the lowest low in the 120 bars before the
    base start up to b (the fixed 6-month window can miss a big-volume advance that began earlier, e.g.
    APOLLO Apr-May 2026). Money flow here: that stretch vs the 100 bars before it. Returns (mf, acc, big, ok)."""
    o, h, l, c, v = (f[k] for k in ("o", "h", "l", "c", "v"))
    s0 = max(0, p0 - look)
    a0 = s0 + int(np.argmin(l[s0:p0 + 1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        sp = v / f["va"]
        up = (c >= f["pc"]) | (o > _shift(h))
        upper = (c - l) >= 0.5 * np.maximum(h - l, 1e-12)
    w = slice(a0, b + 1)
    acc = int(np.sum((sp[w] >= FOOT["acc_x"]) & up[w] & upper[w]))
    big = float(np.nanmax(np.where(up[w] & np.isfinite(sp[w]), sp[w], 0.0)))
    val = c * v
    old = val[max(0, a0 - pre):a0]
    mf = float(val[w].mean() / old.mean()) if len(old) >= 30 and old.mean() > 0 else np.nan
    ok = (np.nan_to_num(mf) >= FOOT["mf"]) or acc >= FOOT["acc"] or big >= FOOT["big"]
    return mf, acc, big, ok


def score(f, b, p0=None, detail=False, rs=None):
    """Rating 0-100 and reason flags for a candidate on bar b, base starting at p0 (detail: each part's 0-1)."""
    o, h, l, c, v, s150, atr = (f[k] for k in ("o", "h", "l", "c", "v", "s150", "atr"))
    a, rp = atr[b], f["rp"][b]
    if p0 is None:
        p0 = base_start(f, b)
        if p0 is None:
            p0 = max(0, b - 30)
    parts, bits = [], 0
    names = ["advance size", "SMA 150 rising", "on the SMA 20", "quiet last candle",
             "last red 3+ days back", "below that red candle's high", "volume footprint", "inverse H&S / rounding bottom",
             "range tightening", "higher lows", "strong green candle with volume"]

    def add(w, s, pos=None, neg=None, lo=0.34, hi=0.75):
        nonlocal bits
        parts.append((w, s))
        if pos is not None and s >= hi:
            bits |= 1 << pos
        if neg is not None and s <= lo:
            bits |= 1 << neg

    # the advance before the base: its size in the stock's own daily ranges (his examples 27-1453; floor 25)
    adv = advance_stats(f, b, p0) if p0 is not None and b - p0 >= 0 else None
    units = adv["units"] if adv else np.nan
    add(2.5, _lin(units, ADV["min_units"], ADV["full_units"]), 0, 23, lo=0.25, hi=0.8)
    add(0.5, (1.0 if s150[b] > s150[b - 20] else 0.0) if np.isfinite(s150[b - 20]) else 0.5, None, 20, lo=0.0)
    # on the SMA 20, in daily ranges (his examples: -0.9 to +0.7)
    add(1.0, _lin(abs(f["d20"][b]), 1.0, 0.6), 7, 19, lo=0.2, hi=0.99)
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
    # volume footprint strength (the hard rule needs any one of the three)
    mf2, acc2, big2, ok2 = _foot_run(f, b, p0)
    fs = max(_lin(np.nan_to_num(f["mf"][b]), 1.0, 2.5), _lin(f["acc"][b], 2, 7), _lin(f["big"][b], 4, 15),
             _lin(np.nan_to_num(mf2), 1.0, 2.5), _lin(acc2, 2, 7), _lin(big2, 4, 15))
    foot = bool(f["foot"][b]) or ok2
    add(1.5, fs if foot else min(fs, 0.2), 3, 17, lo=0.21, hi=0.75)
    # the base, from its start
    add(1.0, _pattern(c, p0, b, rp), 4, None, hi=0.7)
    r10 = h[b - 9:b + 1].max() / l[b - 9:b + 1].min() - 1
    rpb = h[p0:b - 9].max() / l[p0:b - 9].min() - 1 if b - 9 > p0 + 2 else np.nan
    add(0.5, _lin(r10 / rpb if np.isfinite(rpb) and rpb > 0 else np.nan, 1.0, 0.6), 5, None, hi=0.75)
    add(0.3, 1.0 if l[b - 4:b + 1].min() > l[b - 14:b - 4].min() else 0.0)
    O, H, L, C, V = o[p0:b + 1], h[p0:b + 1], l[p0:b + 1], c[p0:b + 1], v[p0:b + 1]
    rng = np.maximum(H - L, 1e-12)
    va = f["va"][p0:b + 1]
    strong = (C > O) & ((C - L) / rng >= 0.7) & ((H - L) >= 1.3 * a) & (V >= 1.5 * va)
    add(0.5, 1.0 if strong.any() else 0.0)
    tw = sum(w for w, _ in parts)
    sc = int(round(100 * sum(w * s for w, s in parts) / tw))
    if not foot:
        bits |= 1 << 31                                       # internal: no footprint in either window
    if detail:
        return sc, bits, {nm: s for nm, (w, s) in zip(names, parts)}
    return sc, bits


def giveback(f, b, p0, look=250):
    """Share of the advance given back by the base, on a log scale: log(base-start high / deepest close in the
    base) over log(base-start high / advance low). His examples 11-34%."""
    h, l, c = f["h"], f["l"], f["c"]
    s0 = max(0, p0 - look)
    lo = l[s0:p0 + 1].min()
    up = np.log(h[p0] / lo) if lo > 0 else np.nan
    return float(np.log(h[p0] / c[p0:b + 1].min()) / up) if up and up > 0 else np.nan


def advance_ok(f, b, p0):
    """Hard rules on the advance before the base: at least 12 daily ranges, and the base gives back at most 35%."""
    a = advance_stats(f, b, p0)
    if not a or a["units"] < ADV["min_units"]:
        return False
    g = giveback(f, b, p0)
    return bool(np.isfinite(g) and g <= ADV["max_giveback"])


def rate(f, b, detail=False, rs=None):
    """Full verdict for a bar that passed candidates(): None if there is no base (not listed),
    else (label, score, bits[, parts, base start]). No volume footprint -> Not A+."""
    p0 = base_start(f, b)
    if p0 is None:
        return None
    if not advance_ok(f, b, p0):
        return None
    r = score(f, b, p0, detail, rs)
    sc, bits = r[0], r[1]
    lb = label(sc) if not bits >> 31 & 1 else 3
    bits &= ~(1 << 31)
    return (lb, sc, bits) + ((r[2], p0) if detail else ())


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


ENTRY = dict(beat=3, gain=0.35, ext=1.0, window=3)   # entry candle (Afzal, 4 Dec 2026)


def entry_ok(f, b):
    """The entry candle that completes the setup (buy at its close): the close beats each of the last 3 closes,
    the day's gain is at least 0.35 daily ranges, and yesterday's close was no more than 1 daily range above
    the SMA 20 (not already broken away). Matches all 20 of his good entry days and none of his 4 'not' days."""
    c, rp, d20 = f["c"], f["rp"], f["d20"]
    n = ENTRY["beat"]
    if b < n + 1 or not np.isfinite(rp[b]) or rp[b] <= 0 or not np.isfinite(d20[b - 1]):
        return False
    return bool(c[b] > c[b - n:b].max() and (c[b] / c[b - 1] - 1) >= ENTRY["gain"] * rp[b] and d20[b - 1] <= ENTRY["ext"])


def trade_close(f, b, cap=250):
    """Buy at the close of the entry candle b. Stop: the low of the entry candle (filled at the stop, or the open
    if it gaps under). Exit: first close below the SMA 30. Ratios only."""
    o, l, c, s30 = f["o"], f["l"], f["c"], f["s30"]
    px, stop = c[b], l[b]
    if not px > stop:
        return None
    risk = 1 - stop / px
    for k in range(b + 1, min(b + cap, len(c))):
        if l[k] <= stop:
            out = min(o[k], stop)
            return dict(ret=out / px - 1, r=(out / px - 1) / risk, held=k - b, risk=risk)
        if np.isfinite(s30[k]) and c[k] < s30[k]:
            return dict(ret=c[k] / px - 1, r=(c[k] / px - 1) / risk, held=k - b, risk=risk)
    return None


def run(prices, days, syms, snaps):
    """Scan every shown stock on every history day. Adds snaps[t]["g"] = Setting up [[j, label, score, reasons]]
    and snaps[t]["e"] = Setup (entry candle today, setting up within the last 3 days; rating carried from the last
    setting-up day). Returns (latest Setting up {symbol: (label, score, reasons)}, stats for the log).
    Trades: every Setup, bought at the entry candle's close (one open position per stock)."""
    day64 = np.array(days, dtype="datetime64[D]")
    T, N = len(days), len(syms)
    shown = np.zeros((T, N), bool)
    for t, x in enumerate(snaps):
        shown[t, x["i"]] = True
    g = [[] for _ in range(T)]
    trades = {1: [], 2: [], 3: []}
    base = []
    feats = {}
    e = [[] for _ in range(T)]                     # setups: entry candle today, setting up in the last 3 days
    alt = dict(trades={1: [], 2: [], 3: []}, n=np.zeros(T, int), skipped=0)   # test: skip late / early entries, wait for the next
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
        last_set, last_r, busy_until = -99, None, -1
        a_set, a_r, a_busy = -99, None, -1                   # the test: the same, but late / early entries are skipped
        for t in np.flatnonzero(ok):
            b = kc[t]
            if t % 25 == j % 25 and b >= MIN_BARS:          # baseline: any shown day, same entry and exits
                tb = trade_close(f, b)
                if tb:
                    base.append(tb)
            eo = None
            is_e = 0 < t - last_set <= ENTRY["window"] and (eo := entry_ok(f, b))
            if 0 < t - a_set <= ENTRY["window"] and (eo if eo is not None else entry_ok(f, b)):
                if any(entry_flags(f, b)):
                    alt["skipped"] += 1                     # not an entry: it stays Setting up and waits
                    a_e = False
                else:
                    a_e = True
                    alt["n"][t] += 1
                    if b > a_busy:
                        tr = trade_close(f, b)
                        if tr:
                            tr["lb"] = a_r[0]
                            alt["trades"][a_r[0]].append(tr)
                            a_busy = b + tr["held"]
            else:
                a_e = False
            if is_e:
                lb, sc, bits = last_r
                e[t].append([int(j), lb, sc, bits])
                if b > busy_until:                          # one open position per stock at a time
                    tr = trade_close(f, b)
                    if tr:
                        tr["lb"] = lb
                        trades[lb].append(tr)
                        busy_until = b + tr["held"]
                if a_e:
                    continue                                 # on its entry day it leaves Setting up
            if not cand[b]:
                continue
            r = rate(f, b)
            if r is None:
                continue
            if not is_e:
                g[t].append([int(j)] + list(r))
                last_set, last_r = t, r
            if not a_e:
                a_set, a_r = t, r
        feats[syms[j]] = (f, d64)
    for t in range(T):
        snaps[t]["g"] = g[t]
        snaps[t]["e"] = e[t]
    latest = {syms[j]: (lb, sc, bits) for j, lb, sc, bits in (g[-1] if T else [])}
    latest_e = {syms[j]: (lb, sc, bits) for j, lb, sc, bits in (e[-1] if T else [])}
    return latest, dict(g=g, e=e, trades=trades, base=base, feats=feats, syms=syms, latest_e=latest_e, alt=alt)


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
    log(f"Setting up per day since {days[s][0] if T else '-'}: list median {np.median(n[s]):.0f} (p90 {np.percentile(n[s], 90):.0f}), "
        f"A+ median {np.median(na[s]):.0f} (p90 {np.percentile(na[s], 90):.0f}, days with none {np.mean(na[s] == 0) * 100:.0f}%), "
        f"Possible median {np.median(npos[s]):.0f}")
    allsc = np.array([y[2] for x in g[s] for y in x])
    if len(allsc):
        log(f"A+ scan scores: p50 {np.percentile(allsc, 50):.0f} p75 {np.percentile(allsc, 75):.0f} p90 {np.percentile(allsc, 90):.0f} "
            f"p95 {np.percentile(allsc, 95):.0f} p98 {np.percentile(allsc, 98):.0f}")
    E = stats.get("e") or [[] for _ in range(T)]
    ne = np.array([len(x) for x in E]); nea = np.array([sum(1 for y in x if y[1] == 1) for x in E])
    log(f"Setup (entry candle) per day: median {np.median(ne[s]):.0f} (p90 {np.percentile(ne[s], 90):.0f}, days with none "
        f"{np.mean(ne[s] == 0) * 100:.0f}%) | from A+ median {np.median(nea[s]):.0f} (p90 {np.percentile(nea[s], 90):.0f}, days with none "
        f"{np.mean(nea[s] == 0) * 100:.0f}%)")
    weeks = max(1, (T - s.start) / 5)
    log(f"Setups from A+ per week: {nea[s].sum() / weeks:.1f}")
    # his examples in this market: Setting up on the marked day, and Setup days in the 10 trading days after
    pos = {sy: j for j, sy in enumerate(stats["syms"])}
    d64all = np.array(days, dtype="datetime64[D]")
    for sym, day in EXAMPLES.get(market, []):
        j = pos.get(sym)
        t0 = int(np.searchsorted(d64all, np.datetime64(day), side="right")) - 1
        if j is None or t0 < 0:
            log(f"  example {sym} {day}: not in the history")
            continue
        lab = lambda y: f"{'A+' if y[1] == 1 else 'Possible' if y[1] == 2 else 'Not'}({y[2]})"
        su = [lab(y) for y in g[t0] if y[0] == j]
        se = [f"{days[t]}:{lab(y)}" for t in range(t0 + 1, min(T, t0 + 11)) for y in E[t] if y[0] == j]
        log(f"  example {sym} {day}: setting up {su[0] if su else 'NO'} | Setup days after: {' '.join(se) if se else 'none in 10 days'}")
    for lb, name in ((1, "A+"), (2, "Possible"), (3, "Not A+")):
        log(f"  Setup trades {name:8s} {_summ(stats['trades'][lb])}")
    log(f"  trades any day (buy at close) {_summ(stats['base'])}")
    if latest:
        aplus = sorted((sy for sy, v in latest.items() if v[0] == 1), key=lambda sy: -latest[sy][1])
        log(f"  Setting up A+ today ({len(aplus)}): {' '.join(aplus[:40])}")
    le = stats.get("latest_e") or {}
    if le:
        log(f"  Setup today ({len(le)}): {' '.join(sorted(le, key=lambda sy: (le[sy][0], -le[sy][1]))[:40])}")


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


def rs_report(stats, days, market, rs, log):
    """RS 1-99 (3/6/9/12 months, ranked within the market each day) for his examples on their marked days,
    and for the scan's list as a baseline, split by base length (short < 60 bars from the base start)."""
    keys = [("r3", "3m"), ("r6", "6m"), ("r9", "9m"), ("r12", "12m")]
    if not rs or any(k not in rs for k, _ in keys):
        return
    pos = {s: j for j, s in enumerate(stats["syms"])}
    d64 = np.array(days, dtype="datetime64[D]")
    for sym, day in EXAMPLES.get(market, []):
        j = pos.get(sym)
        t = int(np.searchsorted(d64, np.datetime64(day), side="right")) - 1
        fd = stats["feats"].get(sym)
        if j is None or t < 0 or not fd:
            log(f"  RS example {sym} {day}: not in the history")
            continue
        f, sd = fd
        b = int(np.searchsorted(sd, d64[t], side="right")) - 1
        p0 = base_start(f, b)
        L = b - p0 if p0 is not None else -1
        log(f"  RS example {sym} {day}: base {L} bars | " + " ".join(f"{nm} {int(rs[k][t, j])}" for k, nm in keys))
    # baseline: one entry per episode (first list day), all labels
    g = stats["g"]
    rows = []
    seen = {}
    for t in range(len(days)):
        for j, lb, sc, bits in g[t]:
            if t - seen.get(j, -99) > 10:
                fd = stats["feats"].get(stats["syms"][j])
                if fd:
                    f, sd = fd
                    b = int(np.searchsorted(sd, d64[t], side="right")) - 1
                    p0 = base_start(f, b)
                    if p0 is not None:
                        rows.append((lb, b - p0, [int(rs[k][t, j]) for k, _ in keys]))
            seen[j] = t
    if not rows:
        return
    for name, sel in (("short bases (<60 bars)", lambda L: L < 60), ("long bases (60+ bars)", lambda L: L >= 60)):
        R = np.array([r[2] for r in rows if sel(r[1])], float)
        if not len(R):
            continue
        med = " ".join(f"{nm} {np.median(R[:, i]):.0f}" for i, (_, nm) in enumerate(keys))
        hi = " ".join(f"{nm}>=90 {np.mean(R[:, i] >= 90) * 100:.0f}%" for i, (_, nm) in enumerate(keys))
        best = np.max(R, axis=1)
        log(f"  RS list baseline, {name}: n {len(R)} | median {med} | {hi} | best-of-four >=90 {np.mean(best >= 90) * 100:.0f}%")


def advance_stats(f, b, p0, look=250):
    """The advance before the base: from the lowest low in the `look` bars before the base start up to the
    base-start high. Size in the stock's own daily ranges (log move / average daily range % during the
    advance), share of closes above the SMA 30, straightness (R2 of log closes vs time), deepest close
    pullback inside the advance in daily ranges."""
    h, l, c = f["h"], f["l"], f["c"]
    s0 = max(0, p0 - look)
    a0 = s0 + int(np.argmin(l[s0:p0 + 1]))
    n = p0 - a0
    if n < 5 or l[a0] <= 0:
        return None
    r_low = float(np.nanmean(f["trp"][max(0, a0 - 19):a0 + 1]))     # normal range in the 20 days up to the low
    r_adv = float(np.nanmean(f["trp"][a0:p0 + 1]))                   # ... and during the advance
    adr = min(x for x in (r_low, r_adv) if x > 0) if (r_low > 0 or r_adv > 0) else np.nan   # the calmer of the two
    if not adr > 0:
        return None
    C = c[a0:p0 + 1]
    y = np.log(C)
    x = np.arange(len(y))
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2) if len(y) > 2 and np.std(y) > 0 else 0.0
    run = np.maximum.accumulate(C)
    with np.errstate(invalid="ignore"):
        above = float(np.nanmean(C > f["s30"][a0:p0 + 1]))
    return dict(move=float(h[p0] / l[a0] - 1), bars=int(n), adr=adr, units=float((h[p0] / l[a0] - 1) / adr),
                above=above, r2=r2, dd=float(np.max(1 - C / run) / adr))


def adv_report(stats, days, market, log):
    """Advance strength for his examples on their marked days, and the scan list as a baseline."""
    d64 = np.array(days, dtype="datetime64[D]")
    for sym, day in EXAMPLES.get(market, []):
        fd = stats["feats"].get(sym)
        if not fd:
            continue
        f, sd = fd
        b = int(np.searchsorted(sd, np.datetime64(day), side="right")) - 1
        p0 = base_start(f, b)
        a = advance_stats(f, b, p0) if p0 is not None else None
        if a:
            log(f"  ADV example {sym} {day}: move {a['move'] * 100:.0f}% in {a['bars']} bars | {a['units']:.1f} daily ranges | "
                f"above SMA30 {a['above'] * 100:.0f}% | straightness {a['r2']:.2f} | deepest pullback {a['dd']:.1f} ranges")
    g = stats["g"]
    rows, seen = [], {}
    for t in range(len(days)):
        for j, lb, sc, bits in g[t]:
            if t - seen.get(j, -99) > 10:
                fd = stats["feats"].get(stats["syms"][j])
                if fd:
                    f, sd = fd
                    b = int(np.searchsorted(sd, d64[t], side="right")) - 1
                    p0 = base_start(f, b)
                    a = advance_stats(f, b, p0) if p0 is not None else None
                    if a:
                        a["lb"] = lb
                        rows.append(a)
            seen[j] = t
    if not rows:
        return
    for k, nm, mul in (("units", "size in daily ranges", 1), ("above", "% closes above SMA30", 100), ("r2", "straightness", 1),
                       ("dd", "deepest pullback (ranges)", 1)):
        v = np.array([r[k] for r in rows]) * mul
        log(f"  ADV list baseline {nm:26s}: n {len(v)} | p10 {np.percentile(v, 10):.1f} p25 {np.percentile(v, 25):.1f} "
            f"p50 {np.percentile(v, 50):.1f} p75 {np.percentile(v, 75):.1f} p90 {np.percentile(v, 90):.1f}")
    U = np.array([r["units"] for r in rows]); A = np.array([r["above"] for r in rows]); D = np.array([r["dd"] for r in rows])
    for u in (25, 30, 40, 50, 75):
        log(f"  ADV list share with size >= {u} ranges: {np.mean(U >= u) * 100:.0f}% | and above SMA30 >= 50%: "
            f"{np.mean((U >= u) & (A >= 0.5)) * 100:.0f}% | and deepest pullback <= 10 ranges: {np.mean((U >= u) & (A >= 0.5) & (D <= 10)) * 100:.0f}%")
    for lb, name in ((1, "A+"), (2, "Possible"), (3, "Not A+")):
        v = np.array([r["units"] for r in rows if r["lb"] == lb])
        if len(v):
            log(f"  ADV size by my label {name:8s}: n {len(v)} median {np.median(v):.1f} | >= 12 ranges {np.mean(v >= 12) * 100:.0f}%")


def _setup_feats(f, b, lb, sc):
    """Measures of one Setup day (entry candle at b) for the very-poor feedback report."""
    c, h, l, rp = f["c"], f["h"], f["l"], f["rp"]
    out = dict(score=sc, label=lb, gain=(c[b] / c[b - 1] - 1) / rp[b] if rp[b] > 0 else np.nan,
               closepos=(c[b] - l[b]) / max(h[b] - l[b], 1e-12), vol=f["v"][b] / f["va"][b] if f["va"][b] > 0 else np.nan,
               prev_d20=f["d20"][b - 1], d20=f["d20"][b], adv=np.nan, giveback=np.nan, base_bars=np.nan, foot_mf=f["mf"][b],
               foot_acc=f["acc"][b], foot_big=f["big"][b], rp=rp[b] * 100)
    p0 = base_start(f, b - 1)
    if p0 is not None:
        a = advance_stats(f, b - 1, p0)
        out.update(base_bars=b - p0, giveback=giveback(f, b - 1, p0), adv=a["units"] if a else np.nan)
    return out


def vp_report(stats, days, market, marks, log, valid=(), aplus_marks=()):
    """Afzal's marks on Setup charts. Very poor vs all other Setups: which measures set them apart (candidate
    hard rules). Valid setups: their trade outcomes (buy at the entry close, stop at its low, exit below SMA 30)
    vs the other Setups. marks / valid: [[day, symbol], ...]."""
    E, syms = stats.get("e") or [], stats["syms"]
    mk = {(d, s) for d, s in marks}
    ok = {(d, s) for d, s in valid}
    ap = {(d, s) for d, s in aplus_marks}
    rows = []
    for t, x in enumerate(E):
        for j, lb, sc, bits in x:
            fd = stats["feats"].get(syms[j])
            if not fd:
                continue
            f, sd = fd
            b = int(np.searchsorted(sd, np.datetime64(days[t]), side="right")) - 1
            r = _setup_feats(f, b, lb, sc)
            r["vp"] = (days[t], syms[j]) in mk
            r["ok"] = (days[t], syms[j]) in ok
            r["key"] = (days[t], syms[j])
            r["tr"] = trade_close(f, b)
            rows.append(r)
    OK = [r for r in rows if r["ok"]]
    if ok:
        log(f"Great / good marks {market}: {len(ok)} marked ({len(ap)} great), {len(OK)} found among {len(rows)} Setups")
        log(f"  trades his great + good : {_summ([r['tr'] for r in OK if r['tr']])}")
        log(f"  trades his great only   : {_summ([r['tr'] for r in OK if r['tr'] and r['key'] in ap])}")
        log(f"  trades the other Setups : {_summ([r['tr'] for r in rows if not r['ok'] and not r['vp'] and r['tr']])}")
    V = [r for r in rows if r["vp"]]
    R = [r for r in rows if not r["vp"]]
    if mk:
        log(f"Invalid marks {market}: {len(mk)} marked, {len(V)} found among {len(rows)} Setups")
        log(f"  trades his invalid      : {_summ([r['tr'] for r in V if r['tr']])}")
    if not V or not R:
        return
    for k in ("score", "adv", "giveback", "base_bars", "gain", "closepos", "vol", "prev_d20", "d20", "foot_mf", "foot_acc", "foot_big", "rp"):
        v = np.array([r[k] for r in V], float); o = np.array([r[k] for r in R], float)
        v, o = v[np.isfinite(v)], o[np.isfinite(o)]
        if len(v) and len(o):
            log(f"  VP {k:10s}: very poor median {np.median(v):7.2f} (p10 {np.percentile(v, 10):7.2f} p90 {np.percentile(v, 90):7.2f}) | "
                f"other Setups median {np.median(o):7.2f} (p10 {np.percentile(o, 10):7.2f} p90 {np.percentile(o, 90):7.2f})")
    for lb, name in ((1, "A+"), (2, "Possible"), (3, "Not A+")):
        log(f"  VP label {name:8s}: {sum(1 for r in V if r['label'] == lb)} of the very poor | {sum(1 for r in R if r['label'] == lb)} of the rest")


# ---------------------------------------------------------------- candidate rules from his Invalid comments (4 Dec 2026)
CAND = dict(up=5, up_hh=4, hh=3, low_age=6, low_ext=3.5, from_low=10)


def entry_flags(f, b):
    """Two candidate hard rules for the entry candle at b, from Afzal's Invalid comments (4 Dec 2026).
    ext  - late in an upswing: "we do not enter at the top of an upswing, we enter from a reversal of a downswing":
           the 5th+ up close in a row, or the 4th with 3+ higher highs and higher lows, or 3.5+ daily ranges above a
           swing low made in the last 6 days.
    early- the base has not turned around yet ("at least one completed round"): the base low is under 10 days old.
    Both measured on his 16 US marks and his 21 good entry days: ext catches 8 Invalid, early 6, no good day."""
    P = CAND
    c, h, l, rp = f["c"], f["h"], f["l"], f["rp"]
    up = 0
    while b - up - 1 > 0 and c[b - up] > c[b - up - 1]:
        up += 1
    hh = 0
    while b - hh - 1 > 0 and h[b - hh] > h[b - hh - 1] and l[b - hh] > l[b - hh - 1]:
        hh += 1
    w = 10
    j = b - w + 1 + int(np.argmin(l[b - w + 1:b + 1]))
    ext = up >= P["up"] or (up >= P["up_hh"] and hh >= P["hh"]) or (b - j <= P["low_age"] and rp[b] > 0 and (c[b] / l[j] - 1) / rp[b] >= P["low_ext"])
    p0 = base_start(f, b)
    if p0 is None:
        p0 = base_start(f, b - 1)
    early = False
    if p0 is not None:
        iL = p0 + int(np.argmin(l[p0:b + 1]))
        early = b - iL < P["from_low"]
    return bool(ext), bool(early)


def rule_report(stats, days, market, log, invalid=(), good=()):
    """What the two candidate rules would do to the Setup list since 2023: Setups per day, trades kept vs dropped,
    and which of his marks they catch. Report only; nothing is filtered."""
    E, syms = stats.get("e") or [], stats["syms"]
    inv, gd = {tuple(x[:2]) for x in invalid}, {tuple(x[:2]) for x in good}
    rows, per = [], []
    for t, x in enumerate(E):
        n0 = n1 = 0
        for j, lb, sc, bits in x:
            fd = stats["feats"].get(syms[j])
            if not fd:
                continue
            f, sd = fd
            b = int(np.searchsorted(sd, np.datetime64(days[t]), side="right")) - 1
            if b < 20:
                continue
            ex, ea = entry_flags(f, b)
            rows.append(dict(key=(days[t], syms[j]), lb=lb, ext=ex, early=ea, tr=trade_close(f, b)))
            n0 += 1; n1 += not (ex or ea)
        if t >= len(E) - 750:
            per.append((n0, n1))
    if not rows:
        return
    n = len(rows)
    cnt = lambda k: sum(r[k] for r in rows)
    both = sum(r["ext"] or r["early"] for r in rows)
    log(f"Candidate rules {market}: {n} Setups | late upswing {cnt('ext')} ({cnt('ext') / n * 100:.0f}%) | "
        f"base not turned {cnt('early')} ({cnt('early') / n * 100:.0f}%) | either {both} ({both / n * 100:.0f}%)")
    p = np.array(per)
    if len(p):
        log(f"  Setups per day (last 3 years): median {np.median(p[:, 0]):.0f} -> {np.median(p[:, 1]):.0f} | "
            f"mean {p[:, 0].mean():.1f} -> {p[:, 1].mean():.1f}")
    keep = [r for r in rows if not (r["ext"] or r["early"])]
    log(f"  trades all Setups       : {_summ([r['tr'] for r in rows if r['tr']])}")
    log(f"  trades kept             : {_summ([r['tr'] for r in keep if r['tr']])}")
    log(f"  trades dropped (late)   : {_summ([r['tr'] for r in rows if r['ext'] and r['tr']])}")
    log(f"  trades dropped (early)  : {_summ([r['tr'] for r in rows if r['early'] and not r['ext'] and r['tr']])}")
    for lb, nm in ((1, "A+"), (2, "Possible"), (3, "Not A+")):
        log(f"  kept {nm:8s}: {_summ([r['tr'] for r in keep if r['lb'] == lb and r['tr']])}")
    A = stats.get("alt")
    if A:
        at = [x for k in (1, 2, 3) for x in A["trades"][k]]
        na = A["n"][-750:]
        log(f"  WAIT FOR THE NEXT ENTRY (skip late / early, stay Setting up): Setups per day median {np.median(na):.0f} mean {na.mean():.1f} | {A['skipped']} skipped")
        log(f"  trades with waiting     : {_summ(at)}")
        for lb, nm in ((1, "A+"), (2, "Possible"), (3, "Not A+")):
            log(f"  waiting {nm:8s}: {_summ(A['trades'][lb])}")
    by = {r["key"]: r for r in rows}
    for lbl, keys in (("Invalid", inv), ("Great/good", gd)):
        if not keys:
            continue
        hit = [k for k in sorted(keys) if k in by]
        tag = lambda r: ("late" if r["ext"] else "") + ("+" if r["ext"] and r["early"] else "") + ("early" if r["early"] else "") or "kept"
        log(f"  his {lbl} marks: " + ", ".join(f"{k[1]} {k[0][5:]} {tag(by[k])}" for k in hit) + (f" | not found {len(keys) - len(hit)}" if len(hit) < len(keys) else ""))


def vshift_report(stats, days, market, log):
    """Every Setup in the history, split by its volume grade on the entry day: how many, and how they traded.
    Report only; nothing is filtered."""
    E, syms = stats.get("e") or [], stats["syms"]
    rows, per = [], []
    for t, x in enumerate(E):
        c = [0, 0, 0]
        for j, lb, sc, bits in x:
            fd = stats["feats"].get(syms[j])
            if not fd:
                continue
            f, sd = fd
            b = int(np.searchsorted(sd, np.datetime64(days[t]), side="right")) - 1
            if b < 20:
                continue
            vs = vol_shift(f["v"], f["h"], b + 1)
            g = vs["grade"] if vs else 0
            c[g] += 1
            rows.append(dict(g=g, lb=lb, tr=trade_close(f, b)))
        if t >= len(E) - 750:
            per.append(c)
    if not rows:
        return
    n = len(rows)
    k = [sum(r["g"] == q for r in rows) for q in (2, 1, 0)]
    log(f"Volume shift Setups {market}: {n} | exceptional {k[0]} ({k[0] / n * 100:.0f}%) | clear {k[1]} ({k[1] / n * 100:.0f}%) | "
        f"none {k[2]} ({k[2] / n * 100:.0f}%)")
    p = np.array(per)
    if len(p):
        log(f"  Setups per day (last 3 years), mean: all {p.sum(1).mean():.1f} | exceptional {p[:, 2].mean():.1f} | "
            f"clear {p[:, 1].mean():.1f} | both {(p[:, 1] + p[:, 2]).mean():.1f}")
    for nm, ok in (("all Setups ", lambda r: True), ("exceptional", lambda r: r["g"] == 2), ("clear      ", lambda r: r["g"] == 1),
                   ("both       ", lambda r: r["g"] > 0), ("none       ", lambda r: r["g"] == 0)):
        log(f"  trades {nm}: {_summ([r['tr'] for r in rows if ok(r) and r['tr']])}")
    for lb, nm in ((1, "A+"), (2, "Possible")):
        for gn, gq in (("exceptional", 2), ("clear", 1), ("none", 0)):
            log(f"  {nm:8s} {gn:11s}: {_summ([r['tr'] for r in rows if r['lb'] == lb and r['g'] == gq and r['tr']])}")


# ---------------------------------------------------------------- strong-stock filter for the list pages (4 Dec 2026)
SHORT_BASE = 40          # trading days: under 8 weeks is a short base (his call)


# per timeframe (his call, 4 Dec 2026): the timeframe a setup belongs to is set by its base length in candles.
# Weekly and monthly: no SMA 150 limit (the 35% give-back is the depth guard); monthly: no volume test.
TF = {
    "d": dict(min_bars=MIN_BARS, base_look=250, base_min=0, base_max=10**6, below150=None, adv_look=250, peak=60, foot=False),
    "w": dict(min_bars=60, base_look=130, base_min=20, base_max=130, below150=-1, adv_look=260, peak=26, foot=False),
    "m": dict(min_bars=30, base_look=120, base_min=20, base_max=120, below150=-1, adv_look=120, peak=12, foot=False),
}


VSHIFT = dict(look=500, min_old=60, min_new=30, base=40, base_min=1.2, exc_move=2.4, clr_move=1.5, clr_burst=2.2, burst_win=10)
# 4 Dec 2026, his calls: burst over 10 days (a 2-week expansion like PNB 9-20 Nov 2026 was diluted over 20),
# Clear burst 2.2x (was 2.7x; INDHOTEL Nov 2026 in, and he accepted 002463 Apr 2026 coming in as Clear)


def vol_shift(v, h, b, P=VSHIFT):
    """Volume transition (his eye: volume moves into a new category and stays there for the up move).
    The step: in the up-to-500 days before bar b, the split day where typical daily volume (mean of log share
    volume) steps up most clearly (largest t-score, at least 60 days before and 30 after). Against the typical
    (median) day before the step:
      move  = typical day from the step to the top of the advance (at least 20 days)
      burst = busiest 10-day stretch (median) after the step
      base  = typical day over the last 40 days, which only has to stay above 1.2x
    Grade 2 Exceptional: move >= 2.4. Grade 1 Clear: move >= 1.5 and burst >= 2.2. Else 0.
    Share volume, not traded value (value rises with price on its own). Returns dict or None."""
    a = max(0, b - P["look"])
    vv = np.nan_to_num(np.asarray(v[a:b], float), nan=0.0)
    n = len(vv)
    if n < P["min_old"] + P["min_new"] + 20:
        return None
    x = np.log(np.maximum(vv, 1.0))
    cs, cs2 = np.cumsum(x), np.cumsum(x * x)
    s = np.arange(P["min_old"], n - P["min_new"] + 1)
    m1 = cs[s - 1] / s
    m2 = (cs[-1] - cs[s - 1]) / (n - s)
    v1 = cs2[s - 1] / s - m1 * m1
    v2 = (cs2[-1] - cs2[s - 1]) / (n - s) - m2 * m2
    sd = np.sqrt(np.maximum((v1 * s + v2 * (n - s)) / n, 0)) + 1e-9
    k = int(np.argmax((m2 - m1) / sd * np.sqrt(s * (n - s) / n)))
    st = int(s[k])
    om = max(float(np.median(vv[:st])), 1.0)
    new = vv[st:]
    hh = np.asarray(h[a + st:b], float)
    pk = st + int(np.nanargmax(hh)) if np.isfinite(hh).any() else st
    move = float(np.median(vv[st:max(pk + 1, st + 20)])) / om
    bw = P["burst_win"]
    burst = float(np.median(np.lib.stride_tricks.sliding_window_view(new, bw), axis=1).max()) / om if len(new) >= bw else 0.0
    base = float(np.median(vv[max(st, n - P["base"]):])) / om
    g = 0
    if base >= P["base_min"]:
        if move >= P["exc_move"]:
            g = 2
        elif move >= P["clr_move"] and burst >= P["clr_burst"]:
            g = 1
    return dict(grade=g, move=move, burst=burst, base=base, step=a + st)


def vol_shift_many(v, h, bs, P=VSHIFT):
    """vol_shift for many end bars of one stock (each b: the days before b), sharing the log volumes and the
    rolling 20-day medians. Same results as vol_shift. Returns a list of (grade, move) per b (None when too short)."""
    vv = np.nan_to_num(np.asarray(v, float), nan=0.0)
    hh = np.asarray(h, float)
    x = np.log(np.maximum(vv, 1.0))
    C = np.concatenate([[0.0], np.cumsum(x)])
    C2 = np.concatenate([[0.0], np.cumsum(x * x)])
    bw = P["burst_win"]
    rm = np.full(len(vv), np.nan)                      # median of the bw days ending at i
    if len(vv) >= bw:
        rm[bw - 1:] = np.median(np.lib.stride_tricks.sliding_window_view(vv, bw), axis=1)
    out = []
    for b in bs:
        a = max(0, b - P["look"])
        n = b - a
        if n < P["min_old"] + P["min_new"] + 20:
            out.append(None)
            continue
        s = np.arange(P["min_old"], n - P["min_new"] + 1)
        tot, tot2 = C[b] - C[a], C2[b] - C2[a]
        c1, c21 = C[a + s] - C[a], C2[a + s] - C2[a]
        m1 = c1 / s
        m2 = (tot - c1) / (n - s)
        v1 = c21 / s - m1 * m1
        v2 = (tot2 - c21) / (n - s) - m2 * m2
        sd = np.sqrt(np.maximum((v1 * s + v2 * (n - s)) / n, 0)) + 1e-9
        st = int(s[int(np.argmax((m2 - m1) / sd * np.sqrt(s * (n - s) / n)))])
        S0 = a + st
        om = max(float(np.median(vv[a:S0])), 1.0)
        seg = hh[S0:b]
        pk = S0 + int(np.nanargmax(seg)) if np.isfinite(seg).any() else S0
        move = float(np.median(vv[S0:max(pk + 1, S0 + 20)])) / om
        burst = float(np.nanmax(rm[S0 + bw - 1:b])) / om if b - S0 >= bw else 0.0
        base = float(np.median(vv[max(S0, b - P["base"]):b])) / om
        g = 0
        if base >= P["base_min"]:
            if move >= P["exc_move"]:
                g = 2
            elif move >= P["clr_move"] and burst >= P["clr_burst"]:
                g = 1
        out.append((g, move))
    return out


def strength(f, b, tf="d"):
    """Big movers (renamed from Strong stocks, 4 Dec 2026; the volume footprint moved out to its own filter,
    vol_shift, so foot is off on every timeframe). Afzal's stock criteria, without timing, on daily, weekly or monthly candles: a big prior advance (25+ of
    the stock's candle ranges, the calmer of the range at the low and during the advance), at most 35% of it given
    back (log scale), and a volume footprint over the advance + base (not on monthly). In a base: the base found by
    base_start with that timeframe's base length (weekly 20-130 candles, monthly 20-120). Not in a base (still
    advancing, or past its base): the advance up to the highest high of the recent candles.
    Returns dict(ok, base) where base is the base length in candles or None."""
    P = TF[tf]
    if b < P["min_bars"]:
        return dict(ok=False, base=None)
    p0 = base_start(f, b, look=P["base_look"], below150=P["below150"])
    if p0 is not None and not (P["base_min"] <= b - p0 + 1 <= P["base_max"]):
        p0 = None                      # a base of another timeframe's length
    pk = p0
    if pk is None:
        s = max(0, b - P["peak"] + 1)
        pk = s + int(np.argmax(f["h"][s:b + 1]))
    a = advance_stats(f, b, pk, look=P["adv_look"])
    g = giveback(f, b, pk, look=P["adv_look"])
    adv = bool(a and a["units"] >= ADV["min_units"] and np.isfinite(g) and g <= ADV["max_giveback"])
    ok = adv and (not P["foot"] or bool(_foot_run(f, b, pk)[3]))
    return dict(ok=ok, base=(b - p0) if p0 is not None else None)
