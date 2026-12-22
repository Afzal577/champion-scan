"""Closest peers for every stock, in order of closeness (his ask, 9 Dec 2026).

One ordered list per stock for the chart's Peers panel, no theme / industry headings. Broad (anything in the
same theme or industry may appear), but ordered:

  tier 1  same hand-checked peer group: direct competitors (same products, same customers)
  tier 2  a related peer group named in "near"; same industry plus a shared theme; or two shared themes
  tier 3  the same industry
  tier 4  one shared theme only (another industry)
Umbrella tags (PSU, macro beneficiaries) never count.

Inside a tier the order is closeness of price behaviour plus dominance: the average of two ranks, the
correlation of daily moves with the market's move taken out (last 126 days), and 50-day traded value
(the stand-in for size; there is no market cap on the data plan).

Hand-checked peer groups come from data/peers_<market>.sealed.json (sealed for the theme key like the theme files;
the plain master copy is kept in his claude.ai project). Shape:
  {"groups": [{"id", "n": name, "m": [symbols, closest / most dominant first], "near": [group ids]}],
   "x": {symbol: [symbols that must never be listed as its peers]},
   "seen": {symbol: "YYYY-MM-DD" last reviewed}}
A group's own order is kept for tier 1 when the stock is its first member's peer list; otherwise tier 1 is
ordered like every tier.

Log lines (symbols and names only, no prices) for the daily review of the Big Gainers:
  PEER|sym|name|industry|themes|group or -|last reviewed or -|peers (sym:tier)|unlinked high correlation (sym:corr%)
"""
import json
import os

import numpy as np

WIN = 126          # days of moves for the correlation
MIN_OVERLAP = 60   # common days needed
LIST_MAX = 25      # peers kept per stock
UNLINKED_MIN = 0.35   # residual correlation that flags a possible missed link in the review lines


def residual_corr(rows, prices):
    """Unit-length residual moves (market move taken out, beta-adjusted) for every row with enough history.
    Returns (symbol -> index, Z matrix n x WIN with NaN days set to 0, mask of valid days)."""
    latest = max(prices[r["s"]]["dates"][-1] for r in rows)
    # common calendar: the latest WIN+1 trading days seen in the market
    alld = sorted({d for r in rows for d in prices[r["s"]]["dates"][-(WIN + 1):]})
    cal = alld[-(WIN + 1):]
    pos = {d: i for i, d in enumerate(cal)}
    R = np.full((len(rows), WIN), np.nan, np.float32)
    for k, r in enumerate(rows):
        p = prices[r["s"]]
        c = np.full(len(cal), np.nan)
        for d, x in zip(p["dates"][-(WIN + 1):], p["close"][-(WIN + 1):]):
            if d in pos and x > 0:
                c[pos[d]] = float(x)
        with np.errstate(invalid="ignore", divide="ignore"):
            R[k] = np.diff(np.log(c))
    R[~np.isfinite(R)] = np.nan
    mkt = np.nanmedian(R, axis=0)
    mkt = np.where(np.isfinite(mkt), mkt, 0)
    ok = np.isfinite(R)
    Z = np.zeros_like(R)
    idx = {}
    for k, r in enumerate(rows):
        m = ok[k]
        if m.sum() < MIN_OVERLAP:
            continue
        x, y = R[k, m], mkt[m]
        vy = float(np.var(y))
        beta = float(np.cov(x, y, bias=True)[0, 1] / vy) if vy > 0 else 0.0
        e = x - beta * y
        e = e - e.mean()
        nrm = float(np.sqrt((e * e).sum()))
        if nrm <= 0:
            continue
        Z[k, m] = e / nrm
        idx[r["s"]] = k
    return idx, Z, latest


def load_curated(path_sealed, path_plain, unseal, key_fn, log):
    data = None
    try:
        if os.path.exists(path_plain):
            data = json.load(open(path_plain))
        elif os.path.exists(path_sealed):
            data = unseal(path_sealed, key_fn())
    except Exception as e:  # never stop the update for this
        log(f"Peers: couldn't open the hand-checked groups ({type(e).__name__})")
    data = data or {}
    for g in data.get("groups") or []:   # a renamed stock can be there under both symbols
        g["m"] = list(dict.fromkeys(g.get("m", [])))
    return data.get("groups") or [], data.get("x") or {}, data.get("seen") or {}


# Umbrella tags (his report, 10 Dec 2026: PETRONET's peers were SBIN, LICI, HAL, PNB through the PSU tag). They say
# who owns a company or which macro story lifts it, not what it does, so they never make two stocks peers.
UMBRELLA = {
    "PSU", "GST cut beneficiaries", "Infrastructure capex", "Rural recovery", "Urban consumption", "Credit growth",
    "Rate cut beneficiaries", "China+1", "India–US trade deal", "Premiumisation", "Steel safeguard duty", "Summer demand",
    "Healthcare expansion", "Data and AI beneficiaries", "Housing demand", "Bank turnaround",
    "Housing Market", "Rate Cut Beneficiaries", "Infrastructure Spending", "Reshoring", "Tariff Beneficiaries",
    "Bank Deregulation", "M&A & IPO Revival", "Meme Stocks", "Latin America", "Return to Office", "GLP-1 Food Risk",
}


def build(market, rows, prices, themes, curated, log, review=None, today_gainers=()):
    """Returns {symbol: [[peer, tier], ...] closest first}. review = set of symbols to print PEER lines for."""
    groups, excl, seen = curated
    by_sym = {r["s"]: r for r in rows}
    gid = {g["id"]: g for g in groups}
    g_of = {}
    for g in groups:
        for s in g.get("m", []):
            if s in by_sym:
                g_of.setdefault(s, []).append(g["id"])
    idx, Z, _ = residual_corr(rows, prices)

    tn = [(t.get("name") if isinstance(t, dict) else str(t)) for t in (themes or [])]
    skip = {i for i, n in enumerate(tn) if n in UMBRELLA}
    th_all, th_main = {}, {}
    for r in rows:
        for ti, lv in r.get("th", []):
            if ti in skip:
                continue
            th_all.setdefault(ti, []).append(r["s"])
            if lv >= 2:
                th_main.setdefault(ti, []).append(r["s"])
    ind_m = {}
    for r in rows:
        if r.get("ind"):
            ind_m.setdefault((r.get("sec"), r["ind"]), []).append(r["s"])
    lv = {r["s"]: float(np.log10(max(r.get("v") or 0, 1e-3))) for r in rows}

    def corr(a, b):
        i, j = idx.get(a), idx.get(b)
        return float(Z[i] @ Z[j]) if i is not None and j is not None else None

    n_cur = 0
    res = {}
    for r in rows:
        s = r["s"]
        tier = {}

        def put(o, t):
            if o != s and o in by_sym and tier.get(o, 9) > t:
                tier[o] = t
        mine = g_of.get(s, [])
        for g in mine:
            for o in gid[g].get("m", []):
                put(o, 1)
            for nid in gid[g].get("near", []):
                for o in (gid.get(nid) or {}).get("m", []):
                    put(o, 2)
        # Overlap decides the tier (his report, 10 Dec 2026: TCS listed data-centre names, MARUTI EV names, before
        # their own industry). Industry and business themes each count once.
        my_th = {ti for ti, _ in r.get("th", []) if ti not in skip}
        my_ind = (r.get("sec"), r["ind"]) if r.get("ind") else None
        share = {}
        for ti in my_th:
            for o in th_all.get(ti, []):
                share[o] = share.get(o, 0) + 1
        same_ind = set(ind_m.get(my_ind, [])) if my_ind else set()
        for o in set(share) | same_ind:
            k = share.get(o, 0)
            if o in same_ind:
                put(o, 2 if k else 3)        # same industry and a shared theme / same industry
            else:
                put(o, 2 if k >= 2 else 4)   # two shared themes / one shared theme only
        for o in excl.get(s, []):
            tier.pop(o, None)
        for o, xs in excl.items():   # exclusions work both ways
            if s in xs:
                tier.pop(o, None)
        out = []
        for t in (1, 2, 3, 4):
            cand = [o for o, x in tier.items() if x == t]
            if not cand:
                continue
            cs = {o: corr(s, o) for o in cand}
            cr = _ranks([cs[o] if cs[o] is not None else -1 for o in cand])
            vr = _ranks([lv[o] for o in cand])
            sc = {o: (a + b) / 2 for o, a, b in zip(cand, cr, vr)}
            same = lambda o: r.get("ind") and by_sym[o].get("ind") == r["ind"] and by_sym[o].get("sec") == r.get("sec")
            cand.sort(key=lambda o: (not same(o), -sc[o]))   # same industry first inside a tier
            if t == 1 and len(mine) == 1:   # the group's own order wins for its members: he reads the list as written
                order = [o for o in gid[mine[0]]["m"] if o in tier and tier[o] == 1]
                if order:
                    cand = order
            out += [[o, t] for o in cand]
        if out:
            res[s] = out[:LIST_MAX]
        n_cur += bool(mine)

    n_some = len(res)
    log(f"Peers {market}: {n_some} of {len(rows)} stocks have peers; {n_cur} in a hand-checked group "
        f"({len(groups)} groups); correlation for {len(idx)} stocks")

    if review:
        names = {r["s"]: r.get("n") or "" for r in rows}
        tnames = [t["name"] for t in themes]
        for s in sorted(review, key=lambda x: -(by_sym[x].get("v") or 0) if x in by_sym else 0):
            r = by_sym.get(s)
            if not r:
                continue
            linked = {o for o, _ in res.get(s, [])}
            i = idx.get(s)
            unl = []
            if i is not None:
                cc = Z @ Z[i]
                for j in np.argsort(-cc)[:40]:
                    o = rows[j]["s"]
                    if o != s and o not in linked and cc[j] >= UNLINKED_MIN:
                        unl.append(f"{o}:{int(round(cc[j] * 100))}")
            ths = ",".join(f"{tnames[ti]}{'*' if l >= 2 else ''}" for ti, l in r.get("th", []) if ti < len(tnames))
            pe = " ".join(f"{o}:{t}" for o, t in res.get(s, [])[:15])
            print(f"PEER|{s}|{names[s]}|{r.get('ind') or ''}|{ths}|{','.join(g_of.get(s, [])) or '-'}|{seen.get(s, '-')}"
                  f"|{pe}|{' '.join(unl[:8])}", flush=True)
        log(f"Peers review {market}: {len(review)} stocks printed")
    return res


def _ranks(vals):
    """0..1 rank, 1 = highest."""
    a = np.asarray(vals, float)
    if len(a) == 1:
        return [1.0]
    o = a.argsort().argsort()
    return list(o / (len(a) - 1))


def review_set(rows, snaps, hsyms, days_back):
    """Today's Big Gainers, or every stock on the Big Gainers scan in the last days_back history days."""
    out = {r["s"] for r in rows if r.get("bo")}
    if days_back and snaps:
        for x in snaps[-days_back:]:
            for j in x.get("k", []):
                out.add(hsyms[int(j)])
    return out
