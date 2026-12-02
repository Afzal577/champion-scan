"""Rectangle (flat-top, flat-bottom box) detector for daily bars.

A box qualifies when, up to the last bar:
  - its ceiling has 2+ separate swing-high touches and its floor 2+ separate swing-low touches
  - almost every close since the box began sits inside it, and the last close is still inside
  - touches on each side are spread over the box (not all at its start)
  - ceiling and floor are flat: not a rising or falling channel, and price does not drift through the box
  - the box is at most 14x the stock's average daily range deep (calm large caps drifting in a wide band are not boxes)
  (tuned on Afzal's stars and crosses, 2 Dec 2026)
  - it lasted 30-300 bars, is 4-65% deep, and formed after a 18%+ rise, near the 1-year high
Nested boxes (same ceiling, higher floor) are kept as separate boxes.
"""
import numpy as np

PIVOT_K = 5            # swing high / low = highest / lowest bar within 5 bars either side
MIN_LEN, MAX_LEN = 30, 300
MIN_DEPTH, MAX_DEPTH = 0.04, 0.65
PRIOR_RISE = 0.18      # the box's ceiling is 18%+ above the low of the 6 months before it
NEAR_HIGH = 0.90       # ceiling at least 90% of the highest high in the year before the box
OUTSIDE_MAX = 0.03     # at most 3% of closes may sit outside the box (beyond the touch tolerance)
TOUCH_GAP = 8          # touches on one side must be 8+ bars apart to count separately


def _pivots(h, l, k=PIVOT_K):
    n = len(h)
    ph, pl = [], []
    for i in range(n):
        a, b = max(0, i - k), min(n, i + k + 1)
        if h[i] >= h[a:b].max():
            ph.append(i)
        if l[i] <= l[a:b].min():
            pl.append(i)
    return np.array(ph, int), np.array(pl, int)


def _touches(idx, vals, level, tol, side):
    """Distinct touches of `level` (pivot values within tol), 8+ bars apart."""
    if side == "top":
        ok = idx[vals >= level * (1 - tol)]
    else:
        ok = idx[vals <= level * (1 + tol)]
    out = []
    for i in ok:
        if not out or i - out[-1] >= TOUCH_GAP:
            out.append(int(i))
    return out


def find_boxes(o, h, l, c, end=None):
    """Boxes still intact on bar `end` (default: last bar). Returns a list of dicts, best first."""
    h, l, c = np.asarray(h, float), np.asarray(l, float), np.asarray(c, float)
    t = len(c) - 1 if end is None else end
    if t < MIN_LEN + 20:
        return []
    lo = max(0, t - MAX_LEN - PIVOT_K)
    ph, pl = _pivots(h[lo:t + 1], l[lo:t + 1])
    ph, pl = ph + lo, pl + lo
    starts = sorted(set(ph.tolist()) | set(pl.tolist()))
    found = []
    for s in starts:
        L = t - s + 1
        if L < MIN_LEN or L > MAX_LEN:
            continue
        hp = ph[ph >= s]; lp = pl[pl >= s]
        if len(hp) < 2 or len(lp) < 2:
            continue
        hv, lv = h[hp], l[lp]
        # ceiling / floor candidates: the 3 highest swing highs and 3 lowest swing lows (one stray wick may not set the level)
        for top in sorted(set(np.sort(hv)[-3:]), reverse=True):
            for bot in sorted(set(np.sort(lv)[:3])):
                if bot <= 0 or top <= bot:
                    continue
                depth = top / bot - 1
                if not (MIN_DEPTH <= depth <= MAX_DEPTH):
                    continue
                tol = min(0.035, max(0.015, 0.12 * depth))
                cw = c[s:t + 1]
                if not (bot <= c[t] <= top):                       # still inside
                    continue
                outside = np.mean((cw > top * (1 + tol)) | (cw < bot * (1 - tol)))
                if outside > OUTSIDE_MAX:
                    continue
                if h[s:t + 1].max() > top * (1 + 2 * tol) or l[s:t + 1].min() < bot * (1 - 2 * tol):
                    continue                                       # a big spike through either side
                tt = _touches(hp, hv, top, tol, "top")
                bt = _touches(lp, lv, bot, tol, "bot")
                if len(tt) < 2 or len(bt) < 2:
                    continue
                if min(tt[0], bt[0]) - s > 3:                      # the box starts at its first touch
                    continue
                if max(tt[-1], bt[-1]) - min(tt[0], bt[0]) < 0.5 * L:
                    continue                                       # touches spread across the box
                if tt[-1] - tt[0] < 0.3 * L or bt[-1] - bt[0] < 0.3 * L:
                    continue                                       # each side tested more than once over time
                pre = slice(max(0, s - 126), s)
                if s - pre.start < 40:
                    continue
                rise = top / l[pre].min() - 1                      # the run-up into the box
                if rise < PRIOR_RISE:
                    continue
                yr = slice(max(0, s - 252), s)
                if top < NEAR_HIGH * h[yr].max():
                    continue
                b = _score(h, l, c, s, t, top, bot, tt, bt, depth, tol, rise)
                f = box_features(h, l, c, None, b)
                if f["hi_slope"] > 0.6 or f["lo_slope"] > 0.8 or f["drift"] > 0.6:
                    continue                                       # a rising channel, not a box
                if f["hi_slope"] < -0.45 or f["lo_slope"] < -0.45 or f["drift"] < -0.5:
                    continue                                       # a falling one
                if f["d_atr"] > 14:
                    continue
                b["score"] = _rescore(b, f)
                b["d_atr"], b["slope"] = f["d_atr"], round(abs(f["hi_slope"]) + abs(f["lo_slope"]), 2)
                found.append(b)
    # near-identical boxes (ceiling within 3%, floor within 5%) count once, best score first;
    # a nested box with a clearly higher floor stays as its own box
    # (within a group, the earliest start scoring within 4 points of the best, so the box is drawn from its first touch)
    found.sort(key=lambda b: (-b["score"], -b["len"]))
    groups = []
    for b in found:
        g = next((g for g in groups if abs(b["top"] / g[0]["top"] - 1) < 0.03 and abs(b["bot"] / g[0]["bot"] - 1) < 0.05), None)
        if g is None:
            groups.append([b])
        else:
            g.append(b)
    keep = []
    for g in groups:
        top = g[0]                                   # best-scoring levels; start from the earliest near-equal box
        s0 = min(b["s"] for b in g if b["score"] >= top["score"] - 4
                 and abs(b["top"] / top["top"] - 1) < 0.01 and abs(b["bot"] / top["bot"] - 1) < 0.02)
        keep.append(dict(top, s=s0, len=top["t"] - s0 + 1))
    keep.sort(key=lambda b: -b["score"])
    return keep


def _rescore(b, f):
    """Final score (0-100), weights set from Afzal's stars and crosses."""
    sc = b["_base"]                                                   # touches 15, flat touches 10, position 20, coil 5
    sc += 15 * max(0, 1 - (abs(f["hi_slope"]) + abs(f["lo_slope"])) / 1.2)   # flat ceiling and floor
    sc += 15 * min(1, max(0, (14 - f["d_atr"]) / 7))                 # 7x daily range or less = full marks
    L = b["len"]
    sc += 10 * (1 if 50 <= L <= 160 else 0.6 if L <= 220 else 0.3)  # 2.5-7.5 months
    sc += 10 * min(1, np.log1p(b["rise"] / 100) / np.log(2))         # run-up into the box (100%+ = full marks)
    return round(sc)


def _score(h, l, c, s, t, top, bot, tt, bt, depth, tol, rise):
    L = t - s + 1
    height = top - bot
    pos = (c[t] - bot) / height                                  # 0 = floor, 1 = ceiling
    flat_top = np.std(h[tt]) / top if len(tt) > 1 else tol
    flat_bot = np.std(l[bt]) / bot if len(bt) > 1 else tol
    recent = (h[t - 9:t + 1].max() - l[t - 9:t + 1].min()) / height  # last 2 weeks' range vs box height
    sc = 0.0
    sc += 15 * min(1, (min(len(tt), 4) + min(len(bt), 3)) / 7)        # touches
    sc += 10 * max(0, 1 - (flat_top + flat_bot) / (2 * tol))        # flat touch points
    sc += 20 * min(1, max(0, pos))                                   # sitting high in the box
    sc += 5 * max(0, 1 - recent)                                     # coiling
    return {"s": int(s), "t": int(t), "top": float(top), "bot": float(bot), "len": int(L), "depth": round(depth * 100, 1),
            "tt": len(tt), "bt": len(bt), "pos": round(pos * 100), "dist": round((top / c[t] - 1) * 100, 1),
            "rise": round(rise * 100), "_base": sc, "score": round(sc)}


def box_features(h, l, c, v, b):
    """Shape measures for one box (ratios only), used to learn from Afzal's stars and crosses."""
    h, l, c = np.asarray(h, float), np.asarray(l, float), np.asarray(c, float)
    v = np.asarray(v, float) if v is not None else None
    s, t, top, bot = b["s"], b["t"], b["top"], b["bot"]
    sl = slice(s, t + 1)
    cs, hs, ls = c[sl], h[sl], l[sl]
    n = len(cs)
    lh = np.log(top / bot)
    pos = (cs - bot) / (top - bot)
    x = np.arange(n)
    lc = np.log(cs)
    k, a = np.polyfit(x, lc, 1)
    fit = k * x + a
    r2 = 1 - np.sum((lc - fit) ** 2) / max(np.sum((lc - lc.mean()) ** 2), 1e-12)
    ph, pl = _pivots(hs, ls)
    def slope(idx, vals):
        if len(idx) < 3:
            return 0.0
        return float(np.polyfit(idx, np.log(vals), 1)[0] * n / lh)   # share of box height the line climbs over the box
    zone, swings = None, 0
    for p in pos:
        z = "u" if p > 0.75 else "d" if p < 0.25 else None
        if z and z != zone:
            if zone:
                swings += 1
            zone = z
    half = n // 2
    rng = lambda a, b_: (a.max() - b_.min())
    contr = rng(hs[half:], ls[half:]) / max(rng(hs[:half], ls[:half]), 1e-9)
    atr = float(np.mean((hs - ls) / cs) * 100)
    out = {
        "len": n, "depth": round((top / bot - 1) * 100, 1), "rise": b.get("rise"), "tt": b["tt"], "bt": b["bt"],
        "pos": b["pos"], "atr": round(atr, 2), "d_atr": round((top / bot - 1) * 100 / atr, 1),
        "drift": round(float(k * n / lh), 2), "r2": round(float(r2), 2),
        "hi_slope": round(slope(ph, hs[ph]), 2), "lo_slope": round(slope(pl, ls[pl]), 2),
        "swings": swings, "mid": round(float(np.mean((pos > 0.25) & (pos < 0.75))), 2),
        "upper": round(float(np.mean(pos > 0.5)), 2), "contr": round(float(contr), 2),
        "pivots": len(ph) + len(pl), "score": b["score"],
    }
    if v is not None and len(v) > t:
        vs = v[sl]
        out["vol20"] = round(float(np.mean(vs[-20:]) / max(np.mean(vs), 1e-9)), 2)
    return out
