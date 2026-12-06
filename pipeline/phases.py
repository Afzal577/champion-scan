"""Theme phases (his ask, 6 Dec 2026): every group's place in a theme's life, today.

  Emerging    - stocks in the group started moving together in the last 5 days to 3 weeks; not confirmed yet.
  Early       - the first leg is confirmed (the group rose 20%+ against the market with most members up);
                the watchlist to buy when the stocks base. An Emerging group moves here once it confirms.
  Established - the run has gone on for months (or the stocks have doubled); watch for a top, for shorts.
                Runs that ended in the last few weeks (gave back 20% against the market) are listed as Topped.

Groups: our theme lists, Twelve Data industries, and packs of stocks found moving together (for Emerging).
Each group is an equal-weight line of its liquid members divided by the benchmark (S&P 500 / Nifty 500),
the same measure the Theme Study used for the start and end of the 158 past themes.

backtest() replays the past themes from the sheet through the same rules and reports, sealed, when each one
would have shown as Emerging / Early / Established / Topped. The public log has counts only.
"""
from collections import Counter, defaultdict

import numpy as np

import study

P = dict(
    rv=0.20,          # a run: the group's line rises 20% from its low; it ends when it gives back 20% from its high
    floor={"us": 1.0, "in": 1.0},   # 20-day average traded value ($M / Rs Cr) for a stock to count in a group
    min_n=3,          # liquid members needed
    # Emerging: a fresh move in the last 3 weeks
    em_days=15, em_rel=0.08, em_mover=0.15, em_movers=3, em_share=0.3, em_fresh=60,
    # Early: first leg confirmed
    ea_med=0.20, ea_breadth=0.5, ea_up=0.15,
    # Established: long or big
    es_days=120, es_med=1.0, es_min=0.5, es_breadth=0.5,   # and the typical stock up 50%+ with half the stocks up
    run_med=0.5,
    es_fresh=60,      # Established must have made a new high (against the market) within this many days
    pack_floor={"us": 10.0, "in": 5.0},   # 20-day traded value for stocks in unnamed packs      # a finished run counts (Topped) only if its typical stock rose 50%+
    topped_days=40,   # a run that ended within this many days shows as Topped
)


def _track(rel):
    """Walk the line once; for every day the current run state (same rules as study.upswings):
    lo[t], hi[t] (indexes), up[t] (a 20% rise is confirmed and not given back), and the last finished run."""
    T = len(rel)
    lo_a = np.zeros(T, int); hi_a = np.zeros(T, int); up_a = np.zeros(T, bool)
    last_end = np.full(T, -1); last_lo = np.full(T, -1); last_hi = np.full(T, -1)
    lo, hi, up = 0, 0, False
    pe = pl = ph = -1
    for i in range(T):
        x = rel[i]
        if np.isfinite(x):
            if not up:
                if not np.isfinite(rel[lo]) or x < rel[lo]:
                    lo = i
                elif x >= rel[lo] * (1 + P["rv"]):
                    up, hi = True, i
            else:
                if x > rel[hi]:
                    hi = i
                elif x <= rel[hi] * (1 - P["rv"]):
                    pe, pl, ph = i, lo, hi
                    up, lo = False, i
        lo_a[i], hi_a[i], up_a[i] = lo, (hi if up else i), up
        last_end[i], last_lo[i], last_hi[i] = pe, pl, ph
    return lo_a, hi_a, up_a, last_end, last_lo, last_hi


class Line:
    """One group's line against the benchmark, with the run state on every day."""

    def __init__(self, grid, cols, floor, base):
        self.cols = np.array(cols)
        self.I, self.n = grid.group_index(self.cols, floor)
        self.rel = self.I / base
        self.rel[~np.isfinite(self.rel)] = np.nan
        self.lo, self.hi, self.up, self.pe, self.pl, self.ph = _track(self.rel)


def _base(grid, ix, market):
    name = "S&P 500" if market == "us" else "Nifty 500"
    s = study._idx_series(grid, {name: ix[name]})[name] if ix and ix.get(name) else None
    if s is None or np.isfinite(s).sum() < len(s) * 0.8:
        s = np.cumprod(1 + np.nan_to_num(grid.mkt))
    ok = np.isfinite(s)
    if (~ok).any() and ok.any():
        s[~ok] = np.interp(np.nonzero(~ok)[0], np.nonzero(ok)[0], s[ok])
    return s


def state(grid, ln, t, floor):
    """The group's phase on day t, with the numbers behind it."""
    cols = ln.cols
    liq = (grid.TV[t, cols] >= floor) & grid.ok_price[t, cols] & np.isfinite(grid.C[t, cols])
    if liq.sum() < P["min_n"] or not np.isfinite(ln.rel[t]):
        return None
    c = grid.C[:, cols]
    lo = int(ln.lo[t])
    # the rise's own start: the last day before today that the line was still within 5% of its low
    # (a group that drifted sideways for months should not count those months as part of the run)
    seg = ln.rel[lo:t + 1]
    near = np.nonzero(seg <= ln.rel[lo] * 1.05)[0]
    lo = lo + int(near[-1]) if len(near) else lo
    with np.errstate(invalid="ignore", divide="ignore"):
        mv = c[t] / c[lo] - 1                       # each member since the run's low
        r15 = c[t] / c[max(0, t - P["em_days"])] - 1
        sma50 = np.nanmean(c[max(0, t - 49):t + 1], 0)
        sma50p = np.nanmean(c[max(0, t - 69):max(1, t - 19)], 0)
    ok = liq & np.isfinite(mv)
    if ok.sum() < P["min_n"]:
        return None
    med = float(np.nanmedian(mv[ok]))
    breadth = float(np.mean(mv[ok] >= P["ea_up"]))
    rg = float(ln.rel[t] / ln.rel[lo] - 1)
    hi_rel = float(np.nanmax(ln.rel[lo:t + 1]))
    hi_i = lo + int(np.nanargmax(ln.rel[lo:t + 1]))
    off = float(ln.rel[t] / hi_rel - 1)
    r15g = float(ln.rel[t] / ln.rel[max(0, t - P["em_days"])] - 1)
    movers = int(np.sum(liq & (r15 >= P["em_mover"])))
    above = float(np.mean((c[t] > sma50)[liq]))
    above_p = float(np.mean((c[max(0, t - 20)] > sma50p)[liq]))
    rel50 = float(np.nanmean(ln.rel[max(0, t - 49):t + 1]))
    s = {"t": t, "lo": lo, "age": t - lo, "rg": rg, "gain": float(ln.I[t] / ln.I[lo] - 1), "med": med, "breadth": breadth,
         "off": off, "since_hi": t - hi_i, "r15": r15g, "movers": movers, "n": int(liq.sum()), "above": above, "above_p": above_p,
         "below50": bool(ln.rel[t] < rel50)}
    if ln.up[t] and s["age"] < P["em_days"]:   # too new to call confirmed
        s["phase"] = "emerging" if movers >= max(P["em_movers"], P["em_share"] * s["n"]) else None
    elif ln.up[t]:
        if s["age"] >= P["es_days"] or med >= P["es_med"]:
            # months in: only a real theme-sized run counts; a slow drift above the market does not
            s["phase"] = ("established" if med >= P["es_min"] and breadth >= P["es_breadth"] and s["since_hi"] <= P["es_fresh"]
                          else None)
        elif med >= P["ea_med"] and breadth >= P["ea_breadth"]:
            s["phase"] = "early"
        else:
            s["phase"] = "thin"   # the line is up 20% but only a few stocks carry it
    else:
        pe = int(ln.pe[t])
        fresh = pe < 0 or t - pe >= P["em_fresh"] or ln.rel[t] < ln.rel[int(ln.ph[t])] * 0.85
        rm = None
        if pe >= 0 and t - pe <= P["topped_days"]:
            pl, ph = int(ln.pl[t]), int(ln.ph[t])
            with np.errstate(invalid="ignore", divide="ignore"):
                m = c[ph] / c[pl] - 1
            m = m[np.isfinite(m) & liq]
            rm = float(np.median(m)) if len(m) >= P["min_n"] else None
        if rm is not None and rm >= P["run_med"]:
            pl, ph = int(ln.pl[t]), int(ln.ph[t])
            s.update({"phase": "topped", "run": [pl, ph, pe], "lo": pl, "age": ph - pl, "med": rm,
                      "rg": float(ln.rel[ph] / ln.rel[pl] - 1), "off": float(ln.rel[t] / ln.rel[ph] - 1), "since_hi": t - ph})
            with np.errstate(invalid="ignore", divide="ignore"):
                m = c[ph] / c[pl] - 1
            s["breadth"] = float(np.mean(m[np.isfinite(m) & liq] >= P["ea_up"]))
        elif r15g >= P["em_rel"] and fresh and movers >= max(P["em_movers"], P["em_share"] * s["n"]):
            s["phase"] = "emerging"
            w = ln.rel[max(0, t - 25):t + 1]
            s["lo"] = max(0, t - 25) + int(np.nanargmin(w))   # where this move started
        else:
            s["phase"] = None
    if s["phase"] in ("established", "topped"):
        sig = []
        if off <= -0.10:
            sig.append("off_high")
        if s["below50"]:
            sig.append("below_50d")
        if above < 0.5 and above < above_p - 0.1:
            sig.append("breadth_falling")
        if s["since_hi"] >= 20:
            sig.append("no_new_high")
        s["top"] = sig
    if s["phase"] == "early":
        s["basing"] = bool(s["since_hi"] >= 8 and -0.15 <= off <= -0.03)
    return s


def _groups(grid, rows, themes, profiles):
    """name -> (kind, key, cols): our themes (primary members if 3+, else all), industries."""
    col = grid.col
    out = {}
    by_th = defaultdict(lambda: ([], []))
    for r in rows:
        if r["s"] not in col:
            continue
        for ti, lv in r.get("th", []):
            by_th[ti][0 if lv >= 2 else 1].append(col[r["s"]])
    for ti, (prim, sec) in by_th.items():
        cols = prim if len(prim) >= 3 else prim + sec
        if len(cols) >= 3:
            out["t:" + themes[ti]["id"]] = ("theme", themes[ti]["id"], themes[ti]["name"], sorted(set(cols)))
    by_ind = defaultdict(list)
    for r in rows:
        if r["s"] in col and r.get("sec") and r.get("ind"):
            by_ind[r["sec"] + " | " + r["ind"]].append(col[r["s"]])
    for k, cols in by_ind.items():
        if len(cols) >= 3:
            out["i:" + k] = ("industry", k, k.split(" | ")[1], sorted(set(cols)))
    return out


def _packs(grid, t, floor, profiles):
    """Stocks up 15%+ in 3 weeks whose daily moves (after the market) match: unnamed groups for Emerging."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r15 = grid.C[t] / grid.C[t - P["em_days"]] - 1
    ok = np.isfinite(r15) & (grid.TV[t] >= floor) & grid.ok_price[t] & (r15 >= P["em_mover"])
    hot = np.nonzero(ok)[0]
    if len(hot) > 300:
        hot = hot[np.argsort(-r15[hot])[:300]]
    return study._link(grid.E[t - 29:t + 1], hot, 0.45, 15) if len(hot) >= 3 else []


def _members(grid, ln, s, floor, k=8):
    """Leaders: liquid members by move since the run's low (Emerging: by the 3-week move)."""
    t, cols = s["t"], ln.cols
    c = grid.C[:, cols]
    a = s["lo"] if s["phase"] != "emerging" else max(0, t - P["em_days"])
    b = s["run"][1] if s.get("run") else t   # Topped: the move up to the peak
    with np.errstate(invalid="ignore", divide="ignore"):
        mv = c[b] / c[a] - 1
    liq = (grid.TV[t, cols] >= floor) & np.isfinite(mv)
    idx = [i for i in np.argsort(-np.nan_to_num(mv, nan=-9)) if liq[i]][:k]
    return [[grid.syms[cols[i]], round(float(mv[i]), 3)] for i in idx]


def live(market, prices, rows, themes, profiles, ix, divisor, min_price, log):
    """Today's phases for the page."""
    grid = study.Grid(prices, divisor, min_price)
    floor = P["floor"][market]
    base = _base(grid, ix, market)
    T = len(grid.days)
    t = T - 1
    groups = _groups(grid, rows, themes, profiles)
    ind = {s: (profiles.get(s) or {}).get("ind") for s in grid.syms}
    found = []
    for gid, (kind, key, name, cols) in groups.items():
        ln = Line(grid, cols, floor, base)
        s = state(grid, ln, t, floor)
        if not s or not s["phase"] or s["phase"] == "thin":
            continue
        s.update({"id": gid, "kind": kind, "key": key, "name": name, "lead": _members(grid, ln, s, floor)})
        found.append(s)
    # unnamed packs, Emerging only (the named groups above get first say)
    named = {x for s in found for x, _ in s["lead"]}
    for k, g in enumerate(_packs(grid, t, P["pack_floor"][market], profiles)):
        syms = {grid.syms[j] for j in g}
        if len(syms & named) >= 0.5 * len(syms):
            continue
        ln = Line(grid, g, floor, base)
        s = state(grid, ln, t, floor)
        if not s:
            continue
        if s["phase"] not in (None, "emerging", "thin") or s["r15"] < P["em_rel"]:
            continue
        s["phase"] = "emerging"
        w = ln.rel[max(0, t - 25):t + 1]
        s["lo"] = max(0, t - 25) + int(np.nanargmin(w))
        inds = Counter(ind.get(x) for x in syms if ind.get(x)).most_common(2)
        s.update({"id": f"p:{k}", "kind": "pack", "key": sorted(syms), "name": " / ".join(i for i, _ in inds) or "Stocks moving together",
                  "lead": _members(grid, ln, s, floor)})
        found.append(s)
    found = _dedupe(found)
    out = []
    for s in found:
        out.append({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k not in ("t", "run")}
                   | {"start": grid.days[s["lo"]], "lo": None,
                      "ended": grid.days[s["run"][2]] if s.get("run") else None,
                      "peak": grid.days[s["run"][1]] if s.get("run") else None})
    cnt = Counter(s["phase"] for s in out)
    log(f"Theme phases {market}: {len(groups)} groups checked; emerging {cnt['emerging']}, early {cnt['early']}, "
        f"established {cnt['established']}, topped {cnt['topped']}")
    return {"asOf": grid.days[t], "bench": "S&P 500" if market == "us" else "Nifty 500", "groups": out}


def _dedupe(found):
    """Themes overlap (many lists share stocks): keep the strongest of groups whose leaders mostly match."""
    rank = {"early": 0, "emerging": 1, "established": 2, "topped": 3}
    found.sort(key=lambda s: (rank[s["phase"]], s["kind"] != "theme", -(s["med"] if s["phase"] != "emerging" else s["r15"])))
    kept = []
    for s in found:
        a = {x for x, _ in s["lead"][:6]}
        dup = next((k for k in kept if k["phase"] == s["phase"] and len(a & {x for x, _ in k["lead"][:6]}) >= 0.5 * max(1, min(len(a), 6))), None)
        if dup:
            dup.setdefault("also", []).append(s["name"])
        else:
            kept.append(s)
    return kept


def backtest(market, prices, csv_text, ix, divisor, min_price, log):
    """Each past theme from the sheet, replayed day by day through the phase rules (sealed for the author)."""
    import csv
    import io
    grid = study.Grid(prices, divisor, min_price)
    floor = P["floor"][market]
    base = _base(grid, ix, market)
    days = grid.days
    rows = list(csv.reader(io.StringIO(csv_text)))
    head = [c.strip().lower() for c in rows[0]]
    col = {k: head.index(k) for k in head if k}
    out = []
    for r in rows[1:]:
        if r[col["market"]].strip().lower() not in study.MARKET_WORDS[market]:
            continue
        a, b = study._date(r[col["start"]]), study._date(r[col["end"]])
        cols = [grid.col[x] for x in r[col["stocks"]].upper().split() if x in grid.col]
        if not a or not b or len(cols) < 3:
            continue
        ia, ib = study._bisect(days, a) - 1, study._bisect(days, b) - 1
        ln = Line(grid, cols, floor, base)
        first = {}
        for t in range(max(60, ia - 40), min(len(days), ib + 60)):
            s = state(grid, ln, t, floor)
            ph = s and s["phase"]
            if ph and ph not in first:
                first[ph] = (days[t], t - ia, round(s["med"], 3))
            for k in (2, 3, 4):
                if ph == "established" and len(s.get("top") or []) >= k and f"top{k}" not in first:
                    first[f"top{k}"] = (days[t], t - ib, round(s["med"], 3))
        c = grid.C[:, cols]
        ea = first.get("early")
        left = None
        if ea:   # what was still left from the Early day to the theme's end (median stock)
            te = study._bisect(days, ea[0]) - 1
            with np.errstate(invalid="ignore", divide="ignore"):
                m = c[ib] / c[te] - 1
            left = round(float(np.nanmedian(m)), 3) if np.isfinite(m).any() else None
        with np.errstate(invalid="ignore", divide="ignore"):
            full = c[ib] / c[ia] - 1
        out.append({"name": r[col["theme"]], "start": a, "end": b, "days": ib - ia, "first": first, "left_after_early": left,
                    "full": round(float(np.nanmedian(full)), 3) if np.isfinite(full).any() else None})
    # false alarms: how often an industry / theme line flagged Early and never became a real run
    log(f"Theme phases back-test {market}: {len(out)} past themes replayed; Early reached by {sum(1 for o in out if 'early' in o['first'])}, "
        f"Emerging first by {sum(1 for o in out if 'emerging' in o['first'] and ('early' not in o['first'] or o['first']['emerging'][0] <= o['first']['early'][0]))}")
    return out


def false_alarms(market, prices, rows, themes, profiles, ix, divisor, min_price, log, start="2021-06-01"):
    """Every named group, every week since `start`: Early flags, and whether that run went on to a real theme
    (the study's bar: typical stock +50% before the run ended). Counts only, plus a sealed list."""
    grid = study.Grid(prices, divisor, min_price)
    floor = P["floor"][market]
    base = _base(grid, ix, market)
    days = grid.days
    t0 = max(60, study._bisect(days, start) - 1)
    res = []
    for gid, (kind, key, name, cols) in _groups(grid, rows, themes, profiles).items():
        ln = Line(grid, cols, floor, base)
        seen_lo = set()
        for t in range(t0, len(days), 5):
            s = state(grid, ln, t, floor)
            run = int(ln.lo[t])   # the run's identity: the tracker's low
            if not s or s["phase"] != "early" or run in seen_lo:
                continue
            seen_lo.add(run)
            # follow this run to its end (or today)
            end = next((u for u in range(t, len(days)) if ln.lo[u] != run or not ln.up[u]), len(days) - 1)
            hi = int(ln.hi[end - 1]) if end > t else t
            c = grid.C[:, ln.cols]
            with np.errstate(invalid="ignore", divide="ignore"):
                m = c[hi] / c[s["lo"]] - 1
                m2 = c[hi] / c[t] - 1
            res.append({"g": name, "kind": kind, "flag": days[t], "start": days[s["lo"]], "peak": days[hi],
                        "med_at_flag": round(s["med"], 3), "med_full": round(float(np.nanmedian(m)), 3),
                        "med_after_flag": round(float(np.nanmedian(m2)), 3), "ongoing": end >= len(days) - 1})
    real = sum(1 for r in res if r["med_full"] >= 0.5)
    log(f"Theme phases false-alarm test {market}: {len(res)} Early flags since {start}; {real} became 50%+ runs")
    return res
