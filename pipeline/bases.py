"""Base Watch scans (his ask, 7 Dec 2026): stocks resting in a base under a high, found weeks before they break out.
Learned from his favourite setups: daily ATHERENERG Apr 2026, SMCI Jan 2024, TVSMOTOR May 2023, INOXWIND Nov 2023,
INOXGREEN Dec 2023, LS Electric (KRX 010120) Feb 2026; weekly SALASAR Dec 2022, SKYGOLD Apr 2026.
Kept broad on purpose ("not narrow, don't miss any"); RS and volume are sort columns on the page, not filters.

Daily (on daily candles; the cached daily candles from 2012 are put in front of the 2021+ prices):
  1. H = highest high of the last 3 years (750 bars), or since listing.
  2. Base start = the first candle in that window whose high came within 5% of H.
  3. Base length 30-250 candles (6 weeks to 12 months).
  4. Run: H >= 1.75x the lowest low of the 12 months (250 bars) before the base start, up to the base start.
  5. Base low (lowest low since the base start) 10-45% under H, and the base gives back <= 50% of the run on a log
     scale: ln(H / base low) <= 0.5 x ln(H / run low).
  6. Close within 30% of H.
  7. Close no more than 5% under the SMA 100.
Weekly (on weekly candles: the cached ones from 2012, then weeks built from the daily prices; his call: weekly setups
are scanned separately and may overlap the daily list):
  1. H = highest high of the last 5 years (260 weeks), or since listing.  2. Base start as above (within 5%).
  3. Base length 26-156 weeks (6 months to 3 years).  4. Run >= 2x the lowest low of the 2 years (104 weeks) before.
  5. Base low 15-60% under H, gives back <= 60% of the run (log).  6. Close within 35% of H.
  7. Close no more than 5% under the 30-week SMA.
A history day uses the last week that was complete at that day's close (the week of a Friday counts on that Friday;
otherwise the week before), so nothing is seen early.
"""
import numpy as np

DAILY = dict(look=750, near=0.95, min_len=30, max_len=250, run_look=250, min_run=1.75,
             min_depth=0.10, max_depth=0.45, giveback=0.5, max_off=0.30, sma=100, sma_slack=0.95)
WEEKLY = dict(look=260, near=0.95, min_len=26, max_len=156, run_look=104, min_run=2.0,
              min_depth=0.15, max_depth=0.60, giveback=0.6, max_off=0.35, sma=30, sma_slack=0.95)
# weekly give-back 0.6, not 0.5 (7 Dec 2026): SALASAR's older Twelve Data prices make its run 3.2x (his TradingView ~10x,
# likely an unadjusted bonus / split), so its base read as giving back 51%. Broad on purpose: his call, "don't miss any".

# His examples, for the check line in the log: (symbol, timeframe, when it broke out). Read off his charts, so all but
# ATHERENERG (exact, from his CSV) are "about": the log finds the first close above the prior high near that date.
EXACT = {"ATHERENERG": "2026-04-09"}
EXAMPLES = {
    "in": [("ATHERENERG", "d", "2026-04-09"), ("TVSMOTOR", "d", "2023-05-08"), ("INOXWIND", "d", "2023-11-06"),
           ("INOXGREEN", "d", "2023-12-01"), ("SALASAR", "w", "2022-12-01"), ("SKYGOLD", "w", "2026-04-20")],
    "us": [("SMCI", "d", "2024-01-18")],
}


def _roll(a, w, fn):
    """Rolling max / min over the last w values (fewer at the start), van Herk / Gil-Werman blocks."""
    n = len(a)
    if n == 0:
        return a.copy()
    fill = -np.inf if fn is np.maximum else np.inf
    x = np.r_[np.full(w - 1, fill), np.asarray(a, float)]
    x = np.r_[x, np.full((-len(x)) % w, fill)]
    b = x.reshape(-1, w)
    pre = fn.accumulate(b, axis=1).ravel()
    suf = fn.accumulate(b[:, ::-1], axis=1)[:, ::-1].ravel()
    i = np.arange(n) + (w - 1)          # window [i-w+1, i] in padded coordinates
    return fn(suf[i - w + 1], pre[i])


def _sma(c, n):
    cs = np.r_[0.0, np.cumsum(c)]
    k = np.minimum(np.arange(1, len(c) + 1), n)
    return (cs[1:] - cs[np.arange(1, len(c) + 1) - k]) / k


def scan(h, l, c, P, eval_from=0):
    """Evaluates the scan on every bar from eval_from. Returns {bar: (base length in bars, % under H, run x)}."""
    h, l, c = (np.asarray(x, float) for x in (h, l, c))
    n = len(c)
    out = {}
    if n < P["min_len"] + 5:
        return out
    H = _roll(h, P["look"], np.maximum)
    lowmin = _roll(l, P["run_look"] + 1, np.minimum)     # lowest low of [s - run_look, s], read at the base start s
    sma = _sma(c, P["sma"])
    with np.errstate(invalid="ignore", divide="ignore"):
        cheap = (c >= (1 - P["max_off"]) * H) & (c >= P["sma_slack"] * sma) & (np.arange(n) >= max(eval_from, P["min_len"]))
    for i in np.flatnonzero(cheap):
        a = max(0, i - P["look"] + 1)
        s = a + int(np.argmax(h[a:i + 1] >= P["near"] * H[i]))
        L = i - s
        if L < P["min_len"] or L > P["max_len"]:
            continue
        run_low = lowmin[s]
        if not run_low > 0 or H[i] < P["min_run"] * run_low:
            continue
        base_low = float(np.min(l[s:i + 1]))
        if not base_low > 0:
            continue
        depth = 1 - base_low / H[i]
        if depth < P["min_depth"] or depth > P["max_depth"]:
            continue
        if np.log(H[i] / base_low) > P["giveback"] * np.log(H[i] / run_low):
            continue
        out[int(i)] = (int(L), round(float((1 - c[i] / H[i]) * 100), 1), round(float(H[i] / run_low), 1), float(H[i]), round(depth * 100))
    return out


def why_not(h, l, c, P, i):
    """Which condition a bar fails, with the numbers (ratios only, no prices), for the log."""
    h, l, c = (np.asarray(x, float) for x in (h, l, c))
    a = max(0, i - P["look"] + 1)
    H = float(np.max(h[a:i + 1]))
    s = a + int(np.argmax(h[a:i + 1] >= P["near"] * H))
    L = i - s
    run_low = float(np.min(l[max(0, s - P["run_look"]):s + 1]))
    base_low = float(np.min(l[s:i + 1]))
    sma = float(np.mean(c[max(0, i - P["sma"] + 1):i + 1]))
    depth = 1 - base_low / H
    gb = np.log(H / base_low) / np.log(H / run_low) if run_low > 0 and H > run_low else 9
    parts = [f"base {L} bars", f"run {H / run_low:.2f}x", f"pullback {depth:.0%}", f"gives back {gb:.0%}",
             f"off high {1 - c[i] / H:.0%}", f"vs SMA {c[i] / sma - 1:+.0%}", f"high set {i - (a + int(np.argmax(h[a:i + 1])))} bars ago"]
    fails = [n for n, bad in (("base length", not P["min_len"] <= L <= P["max_len"]), ("run", H < P["min_run"] * run_low),
                              ("pullback", not P["min_depth"] <= depth <= P["max_depth"]), ("give-back", gb > P["giveback"]),
                              ("off high", c[i] < (1 - P["max_off"]) * H), ("SMA", c[i] < P["sma_slack"] * sma)) if bad]
    return f"fails {', '.join(fails) or 'nothing?'} ({'; '.join(parts)})"


def _week_done(dates):
    """For each daily date: True if that day's close completes its week (a Friday, or the last trading day before
    a later week starts and it is a Friday) - here simply: weekday Friday and the next date is in another week."""
    d = np.array(dates, dtype="datetime64[D]")
    wk = (d.astype(np.int64) + 3) // 7
    fri = ((d.astype(np.int64) + 3) % 7) >= 4          # Monday = 0 ... Friday = 4 (and the odd weekend session)
    nxt_new = np.r_[wk[1:] != wk[:-1], True]           # the last date in the data counts as complete if a Friday
    return fri & nxt_new, wk


def stock_flags(p, long_entry, hist_from, helpers, market=None):
    """One stock. Returns (daily {date: info}, weekly {date: info}) for every daily date >= hist_from, where weekly
    info is the result of the last week complete at that date's close."""
    with_old_daily, tf_series, clip_wicks = helpers
    dd = with_old_daily(p, (long_entry or {}).get("d"))
    dates = list(dd["dates"])
    o, h, l, c = clip_wicks(dd["open"], dd["high"], dd["low"], dd["close"], "d", market)
    start = int(np.searchsorted(np.array(dates), hist_from))
    res_d = scan(h, l, c, DAILY, eval_from=0)          # every bar since 2012: the breakouts need the old years too
    daily = {dates[i]: v for i, v in res_d.items() if i >= start}
    vol = np.asarray(dd["volume"], float)
    bos = breakouts(dates, np.asarray(dd["open"], float), h, l, c, vol, res_d)

    weekly = {}
    bars, n_old = tf_series(p, long_entry, "w")
    if len(bars["dates"]) >= WEEKLY["min_len"] + 5:
        wo, wh, wl, wc = clip_wicks(bars["open"], bars["high"], bars["low"], bars["close"], "w", market)
        res_w = scan(wh, wl, wc, WEEKLY, eval_from=max(0, len(wc) - 300))
        # the daily dates the weekly bars were built from: week key -> weekly bar index
        pd_ = np.array(p["dates"], dtype="datetime64[D]")
        wk_p = (pd_.astype(np.int64) + 3) // 7
        bar_wk = np.r_[np.array([(np.datetime64(x, "D").astype(np.int64) + 3) // 7 for x in bars["dates"][:n_old]], dtype=np.int64),
                       np.unique(wk_p)]
        done, wk = _week_done(p["dates"])
        idx_of = {int(k): q for q, k in enumerate(bar_wk)}
        pdates = list(p["dates"])
        for t in range(int(np.searchsorted(np.array(pdates), hist_from)), len(pdates)):
            k = int(wk[t]) if done[t] else int(wk[t]) - 1
            q = idx_of.get(k)
            if q is None:                       # holiday week etc: the latest week before it
                prior = [kk for kk in (k - 1, k - 2) if kk in idx_of]
                q = idx_of[prior[0]] if prior else None
            if q is not None and q in res_w:
                weekly[pdates[t]] = res_w[q]
    return daily, weekly, bos


# ---- Past breakouts (his ask, 7 Dec 2026): breakouts from the daily Base Watch that followed through, since 2012.
# Breakout: the stock was on the daily list at the previous close and today closes above that base high on a green
# candle (close above the open). Good follow-through: within FT_DAYS trading days it closes FT_GAIN above the breakout
# close before any close under the breakout candle's low (his stop). One entry per base: its first good breakout.
FT_DAYS, FT_GAIN = 120, 0.30


def breakouts(dates, o, h, l, c, v, res):
    """[(breakout bar, base start bar, base weeks, pullback %, run x, outcome, bar of +30% or stop, peak bar, peak gain,
    20-day traded value)] for every breakout attempt; outcome 1 good, 0 stopped / not enough, -1 too recent to judge."""
    n = len(c)
    val = np.convolve(c * v, np.ones(20) / 20, mode="full")[:n]
    out = []
    last_i, last_stop = -1, None   # one attempt per base: after a breakout, the next one needs a new base (one that
    for i in range(1, n):          # started after it), unless the last attempt was stopped out (his Ather 27 Mar -> 9 Apr)
        r = res.get(i - 1)
        if not r or not (c[i] > r[3] and c[i] > o[i]):
            continue
        s = i - 1 - r[0]
        if last_i >= 0 and s <= last_i and not (last_stop is not None and last_stop < i):
            continue
        hit = stop = None
        for j in range(i + 1, min(n, i + 1 + FT_DAYS)):
            if c[j] < l[i]:
                stop = j; break
            if c[j] >= (1 + FT_GAIN) * c[i]:
                hit = j; break
        if hit is not None:
            res_ = 1
        elif stop is not None or i + FT_DAYS < n:
            res_ = 0
        else:
            res_ = -1
        end = min(n, i + 1 + FT_DAYS)
        pk = i + 1 + int(np.argmax(c[i + 1:end])) if end > i + 1 else i
        last_i, last_stop = i, stop
        out.append((i, s, round(r[0] / 5), r[4], r[2], res_, hit if hit is not None else stop, pk,
                    round(float(c[pk] / c[i] - 1) * 100), float(val[i])))
    return out


_W = {}


def _one(j):
    sym = _W["syms"][j]
    p = _W["prices"].get(sym)
    if not p or len(p["close"]) < 40:
        return j, {}, {}, []
    try:
        d, w, b = stock_flags(p, _W["longd"].get(sym), _W["hist_from"], _W["helpers"], _W["market"])
    except Exception:
        return j, {}, {}, []
    return j, d, w, b


def apply(prices, rows, days, hsyms, snaps, latest, longd, helpers, market, log, min_raw_value=0.0, value_divisor=1.0):
    """Today: r["bwd"] / r["bww"] = 1 with r["bdl"] / r["bwl"] base length in weeks and r["bdo"] / r["bwo"] % under
    the high. History: x["kb"] / x["kw"] stock indices and x["kbx"] / x["kwx"] [[weeks, % under high]] alongside."""
    import concurrent.futures as cf
    import multiprocessing as mp
    import os
    import time
    t0 = time.time()
    hist_from = days[0] if days else latest
    syms = list(dict.fromkeys(list(hsyms) + [r["s"] for r in rows]))
    _W.update(syms=syms, prices=prices, longd=longd or {}, hist_from=hist_from, helpers=helpers, market=market)
    workers = max(1, min(os.cpu_count() or 1, 8))
    try:
        with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            results = list(ex.map(_one, range(len(syms)), chunksize=16))
    except Exception as e:
        log(f"Base Watch on one core ({type(e).__name__})")
        results = [_one(j) for j in range(len(syms))]
    _W.clear()
    D = {syms[j]: d for j, d, _, _ in results}
    W = {syms[j]: w for j, _, w, _ in results}
    B = {syms[j]: b for j, _, _, b in results if b}
    nt = {"d": 0, "w": 0, "both": 0}
    for r in rows:
        a = D.get(r["s"], {}).get(latest)
        b = W.get(r["s"], {}).get(latest)
        if a:
            r["bwd"], r["bdl"], r["bdo"] = 1, round(a[0] / 5), a[1]
            nt["d"] += 1
        if b:
            r["bww"], r["bwl"], r["bwo"] = 1, b[0], b[1]
            nt["w"] += 1
        nt["both"] += bool(a and b)
    counts_d, counts_w = [], []
    for day, x in zip(days, snaps):
        kb, kbx, kw, kwx = [], [], [], []
        for j in x["i"]:
            sym = hsyms[j]
            a = D.get(sym, {}).get(day)
            if a:
                kb.append(int(j)); kbx.append([round(a[0] / 5), a[1]])
            b = W.get(sym, {}).get(day)
            if b:
                kw.append(int(j)); kwx.append([b[0], b[1]])
        x["kb"], x["kbx"], x["kw"], x["kwx"] = np.array(kb, int), kbx, np.array(kw, int), kwx
        counts_d.append(len(kb)); counts_w.append(len(kw))
    if counts_d:
        log(f"Base Watch {market}: today daily {nt['d']}, weekly {nt['w']}, both {nt['both']} of {len(rows)} | history "
            f"daily median {int(np.median(counts_d))} a day (range {min(counts_d)}-{max(counts_d)}), weekly median "
            f"{int(np.median(counts_w))} (range {min(counts_w)}-{max(counts_w)}) | {(time.time() - t0) / 60:.1f} min")
    # check line: his examples (no prices; dates and counts only)
    for sym, tf, approx in EXAMPLES.get(market, []):
        try:
            log("Base Watch example " + example_line(sym, tf, approx, prices.get(sym), (longd or {}).get(sym), D.get(sym), W.get(sym), helpers))
        except Exception as e:
            log(f"Base Watch example {sym}: skipped ({type(e).__name__})")
    return nt, breakout_list(B, prices, longd, helpers, min_raw_value, value_divisor, market, log)


def breakout_list(B, prices, longd, helpers, min_raw_value, value_divisor, market, log):
    """The good breakouts for the page, one per base, plus the hit rate of every judged attempt (liquid ones only)."""
    with_old_daily = helpers[0]
    good, n_all, n_good, by_year = [], 0, 0, {}
    for sym, bos in B.items():
        dates = list(with_old_daily(prices[sym], ((longd or {}).get(sym) or {}).get("d"))["dates"])
        seen = set()
        for i, s, wk, dp, run, res, k, pk, gain, val in bos:
            if val < min_raw_value or res < 0:
                continue
            n_all += 1
            y = dates[i][:4]
            by_year.setdefault(y, [0, 0])[0] += 1
            if res != 1:
                continue
            n_good += 1
            by_year[y][1] += 1
            if s in seen:
                continue
            seen.add(s)
            good.append({"s": sym, "d": dates[i], "a": dates[s], "p": dates[pk], "wk": wk, "dp": dp, "run": run,
                         "g": gain, "t": k - i, "v": round(val / value_divisor, 1)})
    good.sort(key=lambda x: x["d"], reverse=True)
    yrs = " ".join(f"{y} {g}/{a}" for y, (a, g) in sorted(by_year.items()))
    log(f"Past breakouts {market}: {n_good} of {n_all} judged breakouts reached +{FT_GAIN:.0%} within {FT_DAYS} days "
        f"before a close under the breakout candle's low; {len(good)} bases listed | by year (good/all): {yrs}")
    return {"list": good, "all": n_all, "good": n_good, "days": FT_DAYS, "gain": round(FT_GAIN * 100),
            "years": {y: [a, g] for y, (a, g) in sorted(by_year.items())}}


def example_line(sym, tf, approx, p, long_entry, dflags, wflags, helpers):
    """Finds the real breakout near `approx` (first close above the prior high of the scan's look-back) and reports
    how early the scan caught the stock: first flag in the year before, flagged 20 trading days before, and the
    flagged days in the last 60 before the breakout."""
    if not p:
        return f"{sym} ({tf}): not in the price data"
    flags = (dflags if tf == "d" else wflags) or {}
    with_old_daily = helpers[0]
    dd = with_old_daily(p, (long_entry or {}).get("d"))
    dates = list(dd["dates"])
    h, c = np.asarray(dd["high"], float), np.asarray(dd["close"], float)
    look = DAILY["look"] if tf == "d" else WEEKLY["look"] * 5
    a = int(np.searchsorted(np.array(dates), approx))
    bo = a if EXACT.get(sym) == approx and a < len(c) else None
    for i in ([] if bo is not None else range(max(1, a - 15), min(len(c), a + 25))):
        if c[i] > np.max(h[max(0, i - look):i]):
            bo = i
            break
    if bo is None:
        return f"{sym} ({tf}): no close above the prior high near {approx}"
    pd_ = list(p["dates"])
    k = int(np.searchsorted(np.array(pd_), dates[bo]))
    yr = [d for d in pd_[max(0, k - 250):k] if d in flags]
    last60 = [d for d in pd_[max(0, k - 60):k] if d in flags]
    d20 = pd_[k - 20] if k >= 20 else None
    why = ""
    if d20 and d20 not in flags:   # why not: on the daily candles, or the last complete week before that day
        with_old_daily, tf_series, clip_wicks = helpers
        if tf == "d":
            o_, h_, l_, c_ = clip_wicks(dd["open"], dd["high"], dd["low"], dd["close"], "d", None)
            why = " | 20 days before it " + why_not(h_, l_, c_, DAILY, dates.index(d20))
        else:
            bars, _ = tf_series(p, long_entry, "w")
            o_, h_, l_, c_ = clip_wicks(bars["open"], bars["high"], bars["low"], bars["close"], "w", None)
            q = int(np.searchsorted(np.array([str(x)[:10] for x in bars["dates"]]), d20, side="right")) - 2
            why = f" | week of {str(bars['dates'][q])[:10]} " + why_not(h_, l_, c_, WEEKLY, q) + f" ({len(c_)} weeks of data)"
    return (f"{sym} ({tf}): breakout {dates[bo]}; first flagged {yr[0] if yr else 'never'} in the year before; "
            f"20 days before ({d20}): {'yes' if d20 in flags else 'no'}; flagged {len(last60)} of the last 60 days before{why}")
