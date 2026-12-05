"""Emerging themes, back-test (his ask, 5 Dec 2026): find packs of stocks that start moving together before
anyone has named the theme, and check whether the method would have caught known cases early.

Three signals:
  1. moving together: stocks that are rising sharply whose daily moves, after taking out the market's move,
     match each other over the last 30 trading days
  2. breakouts close together: the scans' Big Gainers days in the last 15 days count towards "rising"
  3. shared words: a rare word that most of the pack's company descriptions share (e.g. "quantum")

Noise rules: a pack must hold together for two weekly checks in a row, and the shared word must be there,
before it is shown. The log carries symbols, dates, yes / no and counts only (the repo is public).
"""
import re
from collections import Counter

import numpy as np

import scans

TARGETS = {
    "us": {"Quantum": ["RGTI", "QBTS", "IONQ", "QUBT"], "Nuclear": ["OKLO", "SMR", "NNE", "LEU"]},
    "in": {"Optical fibre": ["STLTECH", "HFCL", "AKSHOPTFBR", "BIRLACABLE"]},
}
START = {"us": "2024-01-01", "in": "2025-01-01"}
P = dict(floor=2.0, r20=0.25, r20_bo=0.12, bo_days=15, corr_days=30, corr=0.45, big=15, step=5)
STOP = set("""
about above across after also among another based business businesses company companies company's corporation
customers develops engaged formerly founded from global group headquartered holdings including incorporated
india indian internationally limited listed manufactures markets offers operates other primarily products provides
range related sells services segment segments solutions subsidiaries such their these through together under
united states various well were which with within worldwide years based along engages segment operations
private public principal principally mainly line lines main known name changed name.
""".split())


def _tokens(text):
    return {w for w in re.findall(r"[a-z][a-z\-]{3,}", (text or "").lower()) if w not in STOP}


def _grid(prices, days, divisor):
    D = np.array(days, dtype="datetime64[D]")
    syms, C, V, B = [], [], [], []
    for s, p in prices.items():
        if len(p["close"]) < 151:
            continue
        d = np.array(p["dates"], dtype="datetime64[D]")
        pos = np.searchsorted(D, d)
        ok = pos < len(D)
        ok[ok] &= D[pos[ok]] == d[ok]
        if ok.sum() < 120:
            continue
        cl = np.asarray(p["close"], float)
        vo = np.asarray(p["volume"], float)
        bo = scans.breakout(p["high"], p["low"], p["close"], p["volume"])
        c = np.full(len(D), np.nan); v = np.full(len(D), np.nan); b = np.zeros(len(D), bool)
        c[pos[ok]] = cl[ok]; v[pos[ok]] = cl[ok] * vo[ok] / divisor; b[pos[ok]] = bo[ok]
        syms.append(s); C.append(c); V.append(v); B.append(b)
    return syms, np.array(C).T, np.array(V).T, np.array(B).T   # days x stocks


def _packs(E, idx, thr, big):
    """Groups of stocks whose residual returns match: links at corr >= thr, each member linked to 2+ others,
    and a group that grows past `big` split again at a stricter threshold."""
    X = E[:, idx]
    X = np.where(np.isfinite(X), X, 0.0)
    X = X - X.mean(0)
    sd = X.std(0)
    keep = sd > 0
    idx, X = idx[keep], X[:, keep] / sd[keep]
    if len(idx) < 3:
        return []
    R = (X.T @ X) / X.shape[0]
    out = []

    def split(members, t):
        A = (R[np.ix_(members, members)] >= t)
        np.fill_diagonal(A, False)
        alive = np.ones(len(members), bool)
        while True:   # 2-core: drop stocks linked to fewer than 2 others
            deg = (A & alive[None, :] & alive[:, None]).sum(1)
            drop = alive & (deg < 2)
            if not drop.any():
                break
            alive &= ~drop
        seen = np.zeros(len(members), bool)
        for i in range(len(members)):
            if not alive[i] or seen[i]:
                continue
            comp, stack = [], [i]
            seen[i] = True
            while stack:
                j = stack.pop(); comp.append(j)
                for k in np.nonzero(A[j] & alive & ~seen)[0]:
                    seen[k] = True; stack.append(k)
            if len(comp) < 3:
                continue
            g = [members[j] for j in comp]
            if len(g) > big and t < 0.8:
                split(g, round(t + 0.1, 2))
            else:
                out.append(g)

    split(list(range(len(idx))), thr)
    return [[int(idx[j]) for j in g] for g in out]


def backtest(market, prices, days, divisor, min_price, profiles, rows, themes, log):
    syms, C, V, B = _grid(prices, days, divisor)
    if not syms:
        log("Emerging test: no prices")
        return
    T = len(days)
    with np.errstate(invalid="ignore", divide="ignore"):
        Rr = C[1:] / C[:-1] - 1
    Rr = np.vstack([np.full((1, len(syms)), np.nan), Rr])
    Rr[np.abs(Rr) > 0.6] = np.nan   # bad ticks / splits
    liq_any = np.nanmean(V[-60:], 0) >= P["floor"]
    mkt = np.nanmedian(np.where(liq_any[None, :], Rr, np.nan), 1)
    E = Rr - mkt[:, None]

    # description words, and which of our themes each stock has (for "was it a real theme?")
    desc = {s: (profiles.get(s) or {}).get("d") or "" for s in syms}
    toks = {s: _tokens(t) for s, t in desc.items() if t}
    df = Counter(w for t in toks.values() for w in t)
    ndesc = max(1, len(toks))
    th = {r["s"]: {x[0] for x in r.get("th", []) if x[1] >= 1} for r in rows}

    def word(members):
        have = [toks[s] for s in members if s in toks]
        if len(have) < 3:
            return None
        cnt = Counter(w for t in have for w in t)
        best = None
        for w, n in cnt.items():
            if n >= max(3, 0.5 * len(members)) and df[w] <= max(3, 0.02 * ndesc):
                k = (n / len(members), -df[w])
                if best is None or k > best[0]:
                    best = (k, w)
        return best[1] if best else None

    def our_theme(members):
        c = Counter(t for s in members for t in th.get(s, ()))
        return bool(c) and c.most_common(1)[0][1] >= max(2, 0.5 * len(members))

    t0 = int(np.searchsorted(np.array(days), START[market]))
    t0 = max(t0, 70)
    active, done = [], []
    raw_counts = []
    runs = {}   # stock -> [[first check, last check index, checks]] of each spell as a mover (a gap of 4+ weeks ends one)
    for t in range(t0, T, P["step"]):
        c, c20, c60 = C[t], C[t - 20], C[t - 50:t + 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            r20 = c / c20 - 1
            sma50 = np.nanmean(c60, 0)
            tv = np.nanmean(V[t - 19:t + 1], 0)
        bo = B[t - P["bo_days"] + 1:t + 1].any(0)
        ok = np.isfinite(c) & (c >= min_price) & (tv >= P["floor"]) & (c > sma50) & \
            (np.isfinite(E[t - P["corr_days"] + 1:t + 1]).sum(0) >= P["corr_days"] - 5)
        mv = ok & ((r20 >= P["r20"]) | (bo & (r20 >= P["r20_bo"])))
        idx = np.nonzero(mv)[0]
        if len(idx) > 400:
            idx = idx[np.argsort(-r20[idx])[:400]]
        for j in idx:
            rs = runs.setdefault(syms[j], [])
            if rs and rs[-1][1] >= t - 4 * P["step"]:
                rs[-1][1] = t; rs[-1][2] += 1
            else:
                rs.append([days[t], t, 1])
        packs = _packs(E[t - P["corr_days"] + 1:t + 1], idx, P["corr"], P["big"])
        raw_counts.append(len(packs))
        now = [set(syms[j] for j in g) for g in packs]
        matched = set()
        for g in now:   # follow each pack from week to week
            hit = None
            for a in active:
                if a["last"] >= t - 2 * P["step"] and len(g & a["cur"]) >= 2 and len(g & a["cur"]) / len(g | a["cur"]) >= 0.3:
                    hit = a; break
            if hit:
                hit["cur"] = g; hit["all"] |= g; hit["last"] = t; hit["weeks"] += 1
                matched.add(id(hit))
                if hit["weeks"] >= 2 and hit["confirmed"] is None:
                    hit["confirmed"] = days[t]
                if hit["weeks"] >= 2 and hit["shown"] is None:
                    w = word(hit["all"])
                    if w:
                        hit["shown"] = days[t]; hit["word"] = w
            else:
                a = {"first": days[t], "cur": g, "all": set(g), "last": t, "weeks": 1, "confirmed": None, "shown": None, "word": None}
                active.append(a)
        for a in [a for a in active if a["last"] < t - 2 * P["step"]]:
            active.remove(a); done.append(a)
    done += active

    conf = [a for a in done if a["confirmed"]]
    shown = [a for a in done if a["shown"]]
    real = sum(1 for a in shown if our_theme(a["all"]))
    log(f"Emerging test {market} from {days[t0]} to {days[-1]}: {len(raw_counts)} weekly checks; packs per check "
        f"median {int(np.median(raw_counts)) if raw_counts else 0}; held 2+ weeks {len(conf)}; shown (held + shared word) {len(shown)}; "
        f"of those shown, {real} match one of our themes")
    for name, tg in TARGETS.get(market, {}).items():
        tg = [s for s in tg if s in set(syms)]
        line = f"Emerging test {market} target {name} ({' '.join(tg)}):"
        starts = [f"{s} moves from {', '.join(r[0] for r in runs[s] if r[2] >= 3)[:60] or 'none 3+ weeks'}" for s in tg if s in runs]
        line += " " + ("; ".join(starts) if starts else "no target ever a mover")
        for label, key in (("any pack", "first"), ("held pack", "confirmed"), ("shown", "shown")):
            hits = [a for a in done if a[key] and len(a["all"] & set(tg)) >= 2]
            if hits:
                a = min(hits, key=lambda a: a[key])
                line += f" | {label} {a[key]} with {' '.join(sorted(a['all'] & set(tg)))} (+{len(a['all'] - set(tg))} others)"
            else:
                line += f" | {label}: never"
        log(line)
    for a in sorted(shown, key=lambda a: a["shown"])[-80:]:   # the latest 80 in the log
        mem = sorted(a["all"])
        log(f"Emerging test {market} shown {a['shown']} (first seen {a['first']}, {a['weeks']} weeks): "
            f"{' '.join(mem[:12])}{' …' if len(mem) > 12 else ''} | shared word: yes | our theme: {'yes' if our_theme(a['all']) else 'no'}")
