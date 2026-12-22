"""Theme study (his ask, 6 Dec 2026): find the big multi-month group runs since 2021 in the US and India.

discover() looks at four kinds of groups and keeps the runs that pass the "real theme" rules:
  - industries (Twelve Data labels), our own theme lists, a list of known past themes (CANDIDATES below),
  - and packs found from the data: stocks that each doubled over the same weeks while moving together.
Rules for a run: measured on the group against the market (S&P 500 / Nifty 50), a rise of 40+ trading days
(about 2 months, at most 300) that ends when the group gives back 20% against the market. In that window the
group's equal-weight index rose 50%+ and beat the market by 30+ points, the typical member rose 35%+, and 60%+
of members rose 20%+.

Results are sealed for a private key that only the study's author holds (pipeline/study_pub.pem is the
public half), so the public log only shows counts.
"""
import base64
import gzip
import hashlib
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

INDEX = {
    "us": [("SPY", "ARCX", "S&P 500"), ("QQQ", "XNAS", "Nasdaq 100"), ("IWM", "ARCX", "Russell 2000")],
    # India's benchmark is the Nifty 500 (sealed daily history, carried forward with the MONIFTY500 ETF; see build.py)
    "in": [("MONIFTY500", "XNSE", "Nifty 500"), ("NIFTYBEES", "XNSE", "Nifty 50"), ("MID150BEES", "XNSE", "Nifty Midcap 150"),
           ("JUNIORBEES", "XNSE", "Nifty Next 50")],
}

# Known past themes, so they are measured even if no label groups them. The data decides the dates and moves.
CANDIDATES = {
    "us": {
        "Quantum computing": "RGTI QBTS IONQ QUBT ARQQ LAES",
        "Nuclear / SMR / uranium": "OKLO SMR NNE LEU CCJ UEC UUUU DNN NXE BWXT LTBR",
        "Uranium miners": "CCJ UEC UUUU DNN NXE URG EU",
        "AI power producers": "VST CEG NRG TLN",
        "AI chips 2023": "NVDA AMD AVGO SMCI ARM MRVL ANET",
        "Optical / AI networking": "COHR LITE CIEN AAOI FN CLS CRDO ALAB",
        "Memory and storage": "MU WDC STX SNDK",
        "Neoclouds / AI data centres": "CRWV NBIS IREN CIFR WULF APLD CORZ HUT",
        "Crypto stocks": "COIN MSTR MARA RIOT CLSK HOOD HUT BITF",
        "Drones / defence tech": "AVAV KTOS RCAT UMAC ONDS DPRO PDYN",
        "Space": "RKLB ASTS LUNR RDW PL BKSY SATS FLY",
        "eVTOL": "JOBY ACHR",
        "Rare earths / critical minerals": "MP USAR CRML UAMY TMC NB ALM",
        "Gold and silver miners": "NEM AEM KGC AU GFI HMY CDE HL PAAS AG EXK",
        "Oil and gas 2022": "XOM CVX OXY DVN APA FANG COP EOG HAL SLB",
        "Container shipping": "ZIM MATX DAC GSL SBLK GOGL",
        "Homebuilders": "DHI LEN PHM TOL KBH NVR MTH",
        "Fintech / brokers": "HOOD SOFI AFRM UPST IBKR",
        "China internet": "BABA JD PDD BIDU TCOM BILI",
        "Steel and metals 2021": "X CLF NUE STLD AA FCX",
        "Fertilisers 2022": "CF MOS NTR IPI",
        "Lithium": "ALB PLL LAC SQM",
        "Power equipment / data-centre electrical": "VRT ETN GEV PWR POWL MOD",
        "Cybersecurity": "CRWD ZS NET PANW S FTNT",
    },
    "in": {
        "Railways": "IRFC RVNL IRCON RAILTEL RITES TITAGARH TEXRAIL JWL BEML HBLENGINE KERNEX CONCOR",
        "Defence": "HAL BEL BDL MAZDOCK COCHINSHIP GRSE DATAPATTNS ASTRAMICRO PARAS ZENTEC MTARTECH SOLARINDS MIDHANI DCXINDIA APOLLO",
        "PSU banks": "SBIN BANKBARODA CANBK PNB UNIONBANK INDIANB BANKINDIA MAHABANK UCOBANK CENTRALBK",
        "PSU power and power finance": "PFC RECLTD IREDA NTPC NHPC SJVN POWERGRID NLCINDIA",
        "Power equipment / capital goods": "BHEL SIEMENS ABB CGPOWER POWERINDIA TRITURBINE THERMAX KPIL KEC TARIL VOLTAMP",
        "Transformers": "TARIL VOLTAMP POWERINDIA SHILCTECH",
        "Cables and wires": "POLYCAB KEI RRKABEL FINCABLES UNIVCABLES PARACABLES",
        "Electronics manufacturing (EMS)": "DIXON KAYNES SYRMA AVALON CYIENTDLM AMBER PGEL ELIN",
        "Sugar / ethanol": "BALRAMCHIN TRIVENI DHAMPURSUG BAJAJHIND PRAJIND DWARKESH RENUKA EIDPARRY",
        "Real estate": "DLF GODREJPROP OBEROIRLTY PRESTIGE LODHA BRIGADE SOBHA PHOENIXLTD MAHLIFE",
        "Capital markets": "BSE CDSL MCX ANGELONE CAMS KFINTECH MOTILALOFS NUVAMA 360ONE",
        "Asset managers": "HDFCAMC NAM-INDIA UTIAMC ABSLAMC",
        "Renewables / solar / wind": "SUZLON INOXWIND WAAREEENER PREMIERENE WEBELSOLAR BORORENEW KPIGREEN SWSOLAR INOXGREEN",
        "Metals 2021": "TATASTEEL JSWSTEEL SAIL JINDALSTEL HINDALCO NATIONALUM NMDC VEDL HINDZINC",
        "IT services 2021": "INFY TCS WIPRO HCLTECH TECHM LTIM MPHASIS COFORGE PERSISTENT",
        "Specialty chemicals 2021": "DEEPAKNTR AARTIIND ALKYLAMINE BALAMINES NAVINFLUOR SRF CLEAN TATACHEM",
        "Fertilisers": "CHAMBLFERT RCF NFL FACT GSFC COROMANDEL DEEPAKFERT PARADEEP",
        "Textiles 2021": "KPRMILL VTL GOKEX ARVIND WELSPUNLIV TRIDENT NITINSPIN",
        "Hospitals": "APOLLOHOSP MAXHEALTH NH KIMS MEDANTA RAINBOW YATHARTH",
        "Oil PSUs": "ONGC IOC BPCL HPCL OIL GAIL",
        "Telecom / optical fibre": "STLTECH HFCL AKSHOPTFBR BIRLACABLE TEJASNET",
        "Gold finance and jewellery": "MUTHOOTFIN MANAPPURAM KALYANKJIL SENCO TITAN",
        "AI / data centres": "ANANTRAJ NETWEB E2E",
        "Copper / silver / zinc": "HINDCOPPER VEDL HINDZINC NATIONALUM",
    },
}

R = dict(rv=0.20, min_len=40, max_len=300, gain=0.50, excess=0.30, median=0.35, breadth=0.60, up=0.20, min_n=4,  # group runs
         corr=0.35, big=30)   # packs
FLOOR = {"us": 1.0, "in": 1.0}   # 20-day average traded value at the start ($M / ₹ Cr) for a stock to count
STOP = set("""about above across after also among another based business businesses company companies corporation
customers develops engaged formerly founded from global group headquartered holdings including incorporated india
indian internationally limited listed manufactures markets offers operates other primarily products provides range
related sells services segment segments solutions subsidiaries such their these through together under united states
various well were which with within worldwide years along engages operations private public principal principally
mainly line lines main known name changed america american north south europe asia china kingdom canada sector
industry segment""".split())


RENAMED = {}   # old symbol -> current one, set by build.py


def _symbols(text):
    """The stocks typed in a sheet cell, old symbols replaced by current ones, each once."""
    return list(dict.fromkeys(RENAMED.get(x, x) for x in re.split(r"[\s,;]+", text.upper()) if x))


def _tokens(text):
    return {w for w in re.findall(r"[a-z][a-z\-]{3,}", (text or "").lower()) if w not in STOP}


def upswings(x, rv):
    """(low index, high index) of each rise of the series, a rise ending when it falls rv from its high."""
    out, n = [], len(x)
    if n < 2:
        return out
    lo, hi, up = 0, None, False
    for i in range(1, n):
        if not np.isfinite(x[i]):
            continue
        if not up:
            if not np.isfinite(x[lo]) or x[i] < x[lo]:
                lo = i
            elif x[i] >= x[lo] * (1 + rv):
                up, hi = True, i
        else:
            if x[i] > x[hi]:
                hi = i
            elif x[i] <= x[hi] * (1 - rv):
                out.append((lo, hi))
                up, lo = False, i
    if up:
        out.append((lo, hi))
    return out


class Grid:
    def __init__(self, prices, divisor, min_price):
        counts = Counter(d for p in prices.values() if len(p["dates"]) > 250 for d in p["dates"])
        top = max(counts.values())
        self.days = sorted(d for d, n in counts.items() if n >= 0.5 * top)
        D = np.array(self.days, dtype="datetime64[D]")
        self.syms, C, V = [], [], []
        for s, p in prices.items():
            if len(p["close"]) < 60:
                continue
            d = np.array(p["dates"], dtype="datetime64[D]")
            pos = np.searchsorted(D, d)
            ok = pos < len(D)
            ok[ok] &= D[pos[ok]] == d[ok]
            cl = np.asarray(p["close"], float); vo = np.asarray(p["volume"], float)
            c = np.full(len(D), np.nan); v = np.full(len(D), np.nan)
            c[pos[ok]] = cl[ok]; v[pos[ok]] = cl[ok] * vo[ok] / divisor
            self.syms.append(s); C.append(c); V.append(v)
        self.C = np.array(C, dtype=np.float32).T; self.V = np.array(V, dtype=np.float32).T
        self.col = {s: j for j, s in enumerate(self.syms)}
        with np.errstate(invalid="ignore", divide="ignore"):
            r = self.C[1:] / self.C[:-1] - 1
        r[(r > 1.5) | (r < -0.7)] = np.nan   # bad ticks
        self.R = np.vstack([np.full((1, r.shape[1]), np.nan, np.float32), r])
        tv = np.full_like(self.V, np.nan)
        cs = np.nancumsum(np.nan_to_num(self.V), 0)
        tv[20:] = (cs[20:] - cs[:-20]) / 20
        self.TV = tv
        self.ok_price = self.C >= min_price
        liq = np.nanmean(self.V[-250:], 0) >= 5 * 1.0
        self.mkt = np.nanmedian(np.where(liq[None, :], self.R, np.nan), 1)
        self.E = self.R - self.mkt[:, None]

    def group_index(self, cols, floor):
        """Equal-weight index of the members (each counts on a day if it traded and was liquid then)."""
        r = self.R[:, cols]
        alive = np.isfinite(r) & (self.TV[:, cols] >= floor) & self.ok_price[:, cols]
        n = alive.sum(1)
        m = np.where(n > 0, np.nansum(np.where(alive, r, 0), 1) / np.maximum(n, 1), 0.0)
        return np.cumprod(1 + m), n

    def move(self, j, a, b):
        c = self.C[:, j]
        ca, cb = c[a], c[b]
        if not (np.isfinite(ca) and np.isfinite(cb)) or ca <= 0:
            return None, None
        seg = c[a:b + 1]
        return float(cb / ca - 1), float(np.nanmax(seg) / ca - 1)


def _idx_series(grid, idx_prices):
    out = {}
    D = np.array(grid.days, dtype="datetime64[D]")
    for name, p in idx_prices.items():
        d = np.array(p["dates"], dtype="datetime64[D]")
        c = np.asarray(p["close"], float)
        pos = np.searchsorted(d, D, side="right") - 1   # last close on or before each day
        s = np.where(pos >= 0, c[np.clip(pos, 0, None)], np.nan)
        out[name] = s
    return out


def _best_window(rel, lo, hi, max_len, min_len):
    """Within a long rise, the stretch of at most max_len days where the group gained most on the market."""
    best, bl, bh = -1.0, lo, hi
    for e in range(lo + min_len, hi + 1):
        a = max(lo, e - max_len)
        k = a + int(np.nanargmin(rel[a:e - min_len + 1]))
        g = rel[e] / rel[k]
        if g > best:
            best, bl, bh = g, k, e
    return bl, bh


def _runs_for(grid, cols, floor, idx, label, kind, names, extra=None):
    cols = [c for c in cols if c is not None]
    if len(cols) < R["min_n"]:
        return []
    I, n = grid.group_index(np.array(cols), floor)
    base = next((s for s in idx.values() if np.isfinite(s).sum() > len(s) * 0.8), None)
    if base is None:
        base = np.cumprod(1 + np.nan_to_num(grid.mkt))
    base = np.where(np.isfinite(base), base, np.nan)
    base = np.array([v if np.isfinite(v) else np.nan for v in base])
    ok = np.isfinite(base)
    base[~ok] = np.interp(np.nonzero(~ok)[0], np.nonzero(ok)[0], base[ok]) if ok.any() and (~ok).any() else base[~ok]
    rel = I / base
    out = []
    for lo, hi in upswings(rel, R["rv"]):
        if hi - lo < R["min_len"]:
            continue
        if hi - lo > R["max_len"]:
            lo, hi = _best_window(rel, lo, hi, R["max_len"], R["min_len"])
        if n[lo + 1:hi + 1].max(initial=0) < R["min_n"]:
            continue
        g = float(I[hi] / I[lo] - 1)
        if g < R["gain"]:
            continue
        ig = {k: (float(s[hi] / s[lo] - 1) if np.isfinite(s[lo]) and np.isfinite(s[hi]) and s[lo] > 0 else None) for k, s in idx.items()}
        b = float(base[hi] / base[lo] - 1)
        if g - b < R["excess"]:
            continue
        mem = []
        for j in cols:
            if not (grid.TV[lo, j] >= floor * 0.5 and grid.ok_price[lo, j]):
                continue
            mv, pk = grid.move(j, lo, hi)
            if mv is None:
                continue
            mem.append({"s": grid.syms[j], "n": names.get(grid.syms[j], ""), "move": round(mv, 3), "peak": round(pk, 3),
                        "tv": round(float(grid.TV[lo, j]), 2)})
        if len(mem) < R["min_n"]:
            continue
        med = float(np.median([m["move"] for m in mem]))
        breadth = sum(1 for m in mem if m["move"] >= R["up"]) / len(mem)
        if breadth < R["breadth"] or med < R["median"]:
            continue
        mem.sort(key=lambda m: -m["move"])
        run = {"kind": kind, "group": label, "start": grid.days[lo], "end": grid.days[hi], "days": int(hi - lo),
               "gain": round(g, 3), "index": {k: (round(v, 3) if v is not None else None) for k, v in ig.items()},
               "median_move": round(med, 3), "breadth": round(breadth, 2), "n": len(mem), "n_group": len(cols),
               "members": mem[:30], "ongoing": bool(hi >= len(I) - 6)}
        if extra:
            run.update(extra)
        out.append(run)
    return out


def _packs(grid, floor, min_price, toks, df, ndesc, ind, themes_of, names):
    """Each week, the stocks up 80%+ over the last 60 days that moved together (after taking out the market);
    packs that hold together for 4+ weekly checks are kept."""
    T = len(grid.days)
    active, done, nhot = [], [], 0
    for t in range(80, T, 5):
        with np.errstate(invalid="ignore", divide="ignore"):
            r60 = grid.C[t] / grid.C[t - 60] - 1
        ok = np.isfinite(r60) & (grid.TV[t - 60] >= floor) & grid.ok_price[t - 60] & (r60 >= 0.8)
        hot = np.nonzero(ok)[0]
        if len(hot) > 300:
            hot = hot[np.argsort(-r60[hot])[:300]]
        nhot += len(hot)
        groups = _link(grid.E[t - 59:t + 1], hot, R["corr"], R["big"])
        now = [set(int(j) for j in g) for g in groups]
        for g in now:
            hit = None
            for a in active:
                if a["last"] >= t - 15 and len(g & a["cur"]) >= 2 and len(g & a["cur"]) / len(g | a["cur"]) >= 0.25:
                    hit = a; break
            if hit:
                hit["cur"] = g; hit["all"] |= g; hit["last"] = t; hit["weeks"] += 1
            else:
                active.append({"first": t, "last": t, "cur": g, "all": set(g), "weeks": 1})
        for a in [a for a in active if a["last"] < t - 15]:
            active.remove(a); done.append(a)
    done += active
    out = []
    for a in done:
        if a["weeks"] < 4 or len(a["all"]) < R["min_n"]:
            continue
        cols = sorted(a["all"])
        syms = [grid.syms[j] for j in cols]
        have = [toks[s] for s in syms if s in toks]
        cnt = Counter(w for t in have for w in t)
        words = sorted(((w, k) for w, k in cnt.items() if k >= 2 and df[w] <= max(3, 0.03 * ndesc)),
                       key=lambda x: (-x[1], df[x[0]]))[:8]
        inds = Counter(ind.get(s) for s in syms if ind.get(s))
        ths = Counter(t for s in syms for t in themes_of.get(s, ()))
        out.append({"cols": cols, "syms": syms, "lo": max(0, a["first"] - 60), "hi": a["last"], "weeks": a["weeks"],
                    "words": [[w, k] for w, k in words], "industry": inds.most_common(3), "our_theme": ths.most_common(3), "n": len(syms)})
    return out, nhot


def _link(E, idx, thr, big):
    X = E[:, idx].astype(float)
    X = np.where(np.isfinite(X), X, 0.0)
    X = X - X.mean(0)
    sd = X.std(0)
    keep = sd > 0
    idx, X = idx[keep], X[:, keep] / sd[keep]
    if len(idx) < 3:
        return []
    Rm = (X.T @ X) / X.shape[0]
    out = []

    def split(members, t):
        A = Rm[np.ix_(members, members)] >= t
        np.fill_diagonal(A, False)
        alive = np.ones(len(members), bool)
        while True:
            deg = (A & alive[None, :] & alive[:, None]).sum(1)
            drop = alive & (deg < 2)
            if not drop.any():
                break
            alive &= ~drop
        seen = np.zeros(len(members), bool)
        for i in range(len(members)):
            if not alive[i] or seen[i]:
                continue
            comp, st = [], [i]
            seen[i] = True
            while st:
                j = st.pop(); comp.append(j)
                for k in np.nonzero(A[j] & alive & ~seen)[0]:
                    seen[k] = True; st.append(k)
            if len(comp) < 3:
                continue
            g = [members[j] for j in comp]
            if len(g) > big and t < 0.8:
                split(g, round(t + 0.1, 2))
            else:
                out.append(g)

    split(list(range(len(idx))), thr)
    return [[int(idx[j]) for j in g] for g in out]


def seal_for(pub_path, obj):
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    pub = serialization.load_pem_public_key(open(pub_path, "rb").read())
    der = pub.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    aes, iv = os.urandom(32), os.urandom(12)
    data = AESGCM(aes).encrypt(iv, gzip.compress(json.dumps(obj, separators=(",", ":")).encode()), None)
    k = pub.encrypt(aes, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    return {"fp": hashlib.sha256(der).hexdigest()[:16], "k": base64.b64encode(k).decode(),
            "iv": base64.b64encode(iv).decode(), "data": base64.b64encode(data).decode()}


def discover(market, prices, idx_prices, stocks, profiles, rows, themes, divisor, min_price, out_path, log):
    grid = Grid(prices, divisor, min_price)
    floor = FLOOR[market]
    idx = _idx_series(grid, idx_prices)
    names = {s: (stocks.get(s) or {}).get("name", "") for s in grid.syms}
    ind = {s: (profiles.get(s) or {}).get("ind") for s in grid.syms}
    sec = {s: (profiles.get(s) or {}).get("sec") for s in grid.syms}
    toks = {s: _tokens((profiles.get(s) or {}).get("d")) for s in grid.syms if (profiles.get(s) or {}).get("d")}
    df = Counter(w for t in toks.values() for w in t)
    ndesc = max(1, len(toks))
    tnames = [t["name"] for t in themes]
    themes_of = {r["s"]: {tnames[x[0]] for x in r.get("th", []) if x[1] >= 1} for r in rows}
    found = []
    # 1. industries
    by_ind = defaultdict(list)
    for s, i in ind.items():
        if i:
            by_ind[i].append(grid.col[s])
    for i, cols in by_ind.items():
        found += _runs_for(grid, cols, floor, idx, i, "industry", names, {"sector": Counter(sec[grid.syms[c]] for c in cols).most_common(1)[0][0]})
    # 2. our themes
    by_th = defaultdict(list)
    for s, ts in themes_of.items():
        for t in ts:
            if s in grid.col:
                by_th[t].append(grid.col[s])
    for t, cols in by_th.items():
        found += _runs_for(grid, cols, floor, idx, t, "our_theme", names)
    # 3. known past themes
    for t, syms in CANDIDATES.get(market, {}).items():
        cols = [grid.col.get(s) for s in syms.split()]
        missing = [s for s in syms.split() if s not in grid.col]
        found += _runs_for(grid, cols, floor, idx, t, "candidate", names, {"missing": missing})
    # 4. packs from the data
    packs, nev = _packs(grid, floor, min_price, toks, df, ndesc, ind, themes_of, names)
    for k, p in enumerate(packs):
        lab = f"pack {k + 1}: " + ", ".join(w for w, _ in p["words"][:4])
        runs = _runs_for(grid, p["cols"], floor, idx, lab, "pack", names,
                         {"words": p["words"], "industry": p["industry"], "our_theme": p["our_theme"], "pack_n": p["n"],
                          "pack_from": grid.days[p["lo"]], "pack_to": grid.days[p["hi"]], "weeks": p["weeks"]})
        runs = [r for r in runs if r["end"] >= grid.days[p["lo"]] and r["start"] <= grid.days[p["hi"]]]   # the run the pack was found in
        if not runs:   # still keep the pack itself so it can be reviewed
            found.append({"kind": "pack_unconfirmed", "group": lab, "start": grid.days[p["lo"]], "end": grid.days[p["hi"]],
                          "syms": p["syms"][:40], "words": p["words"], "industry": p["industry"], "our_theme": p["our_theme"]})
        found += runs
    kinds = Counter(r["kind"] for r in found)
    log(f"Theme study {market}: {len(grid.syms)} stocks, {len(grid.days)} days from {grid.days[0]}; index proxies "
        f"{', '.join(k for k in idx)}; {nev} hot stock-weeks, {len(packs)} packs; group runs kept: "
        + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    out = {"market": market, "days": [grid.days[0], grid.days[-1]], "rules": R, "runs": found,
           "candidates_missing": {t: [s for s in syms.split() if s not in grid.col] for t, syms in CANDIDATES.get(market, {}).items()}}
    json.dump(seal_for(os.path.join(os.path.dirname(__file__), "study_pub.pem"), out), open(out_path, "w"))
    log(f"Theme study {market}: results sealed ({os.path.getsize(out_path) // 1024} KB)")


# ---- Theme Study tab: themes come from his Google Sheet (Themes tab, CSV link kept in a GitHub secret) ----
MARKET_WORDS = {"us": {"us", "usa", "united states", "america"}, "in": {"india", "in", "nse"}}


def _date(text):
    import datetime as dt
    t = (text or "").strip()
    for f in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%Y/%m/%d"):
        try:
            return dt.datetime.strptime(t, f).date().isoformat()
        except ValueError:
            pass
    return None


def sheet_themes(market, csv_text, prices, idx_prices, names, log):
    """The sheet's rows for this market, with each stock's move from the start to the end date (close to close),
    its best close in between, the typical (median) move, and the index moves over the same dates."""
    import csv
    import io
    rows = list(csv.reader(io.StringIO(csv_text)))
    if not rows:
        return [], set()
    head = None
    for i, r in enumerate(rows[:10]):   # the header row: the one that names Market, Theme, Start, End and Stocks
        low = [c.strip().lower() for c in r]
        if {"market", "theme", "start", "end", "stocks"} <= set(low):
            head, rows = low, rows[i + 1:]
            break
    if head is None:
        log("Theme Study: the sheet has no header row with Market, Theme, Start, End, Stocks")
        return [], set()
    col = {k: head.index(k) for k in head if k}
    get = lambda r, k: (r[col[k]].strip() if k in col and col[k] < len(r) else "")
    drove_k = next((k for k in head if k.startswith("what drove")), None)
    notes_k = next((k for k in head if k.startswith("notes")), None)
    out, need, bad = [], set(), 0
    for r in rows:
        if get(r, "market").lower() not in MARKET_WORDS[market] or not get(r, "theme"):
            continue
        a, b = _date(get(r, "start")), _date(get(r, "end"))
        syms = _symbols(get(r, "stocks"))
        if not a or not syms:
            bad += 1
            continue
        b = b or max(p["dates"][-1] for p in prices.values())
        mem = []
        for s in syms:
            p = prices.get(s)
            if not p:
                mem.append({"s": s, "n": names.get(s, ""), "mv": None, "pk": None})
                continue
            d = p["dates"]
            ia = max(0, _bisect(d, a) - 1) if d[0] <= a else 0
            ib = _bisect(d, b) - 1
            if ib <= ia:
                mem.append({"s": s, "n": names.get(s, ""), "mv": None, "pk": None})
                continue
            c = np.asarray(p["close"], float)
            mem.append({"s": s, "n": names.get(s, ""), "mv": round(float(c[ib] / c[ia] - 1), 4),
                        "pk": round(float(c[ia:ib + 1].max() / c[ia] - 1), 4), "a": d[ia]})
            need.add(s)
        mv = [m["mv"] for m in mem if m["mv"] is not None]
        idx = []
        for name, p in idx_prices.items():
            d = p["dates"]
            ia, ib = max(0, _bisect(d, a) - 1), _bisect(d, b) - 1
            if ib > ia:
                idx.append([name, round(float(p["close"][ib] / p["close"][ia] - 1), 4)])
        out.append({"name": get(r, "theme"), "start": a, "end": b, "drove": get(r, drove_k) if drove_k else "",
                    "notes": get(r, notes_k) if notes_k else "", "med": round(float(np.median(mv)), 4) if mv else None,
                    "stocks": sorted(mem, key=lambda m: -(m["mv"] if m["mv"] is not None else -9)), "idx": idx})
    log(f"Theme Study {market}: {len(out)} themes from the sheet, {len(need)} stocks with prices"
        + (f"; {bad} rows skipped (no start date or no stocks)" if bad else ""))
    return out, need


ST2_BARS, ST2_MIN = 60, 3   # his rule (15 Dec 2026): Stage 2 = 60+ bars in a row above a rising 30 SMA, daily or weekly


def _stage2_runs(dates, close, n=30, bars=ST2_BARS):
    """[(first date, last date)] of each stretch of `bars`+ bars in a row where the close is above its n-bar SMA
    and the SMA is higher than the bar before."""
    c = np.asarray(close, float)
    if len(c) < n + bars:
        return []
    cs = np.cumsum(np.insert(c, 0, 0.0))
    sma = np.full(len(c), np.nan)
    sma[n - 1:] = (cs[n:] - cs[:-n]) / n
    ok = np.zeros(len(c), bool)
    ok[n:] = (c[n:] > sma[n:]) & (sma[n:] > sma[n - 1:-1])
    out, i = [], 0
    while i < len(c):
        if ok[i]:
            j = i
            while j + 1 < len(c) and ok[j + 1]:
                j += 1
            if j - i + 1 >= bars:
                out.append((dates[i], dates[j]))
            i = j + 1
        else:
            i += 1
    return out


def _weekly(dates, close):
    import datetime as dt
    wd, wc = [], []
    for d, c in zip(dates, close):
        k = dt.date.fromisoformat(d).isocalendar()[:2]
        if wd and wd[-1][0] == k:
            wd[-1] = (k, d); wc[-1] = c
        else:
            wd.append((k, d)); wc.append(c)
    return [d for _, d in wd], wc


def stage2(prices, sym, start, end):
    """'D' or 'W' if the stock was in Stage 2 on the daily or weekly chart at some point between start and end."""
    p = prices.get(sym)
    if not p:
        return None
    d = list(p["dates"])
    for tf, (dd, cc) in (("D", (d, p["close"])), ("W", _weekly(d, p["close"]))):
        if any(a <= end and b >= start for a, b in _stage2_runs(dd, cc)):
            return tf
    return None


def finder_themes(market, items, prices, idx_prices, names, log):
    """The finder's runs ({name, start, end, stocks, drove, year}), measured like the sheet's rows. Only stocks in
    Stage 2 (daily or weekly) during the run count, and a run needs ST2_MIN of them (his rule, 15 Dec 2026)."""
    import csv
    import io
    keep, dropped = [], 0
    for it in items:
        st = []
        for s in it["stocks"]:
            tf = stage2(prices, s, it["start"], it["end"])
            if tf:
                st.append((s, tf))
        if len(st) < ST2_MIN:
            dropped += 1
            continue
        keep.append({**it, "stocks": [s for s, _ in st], "_tf": dict(st)})
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Market", "Theme", "Start", "End", "Stocks", "What drove it", "Notes"])
    word = "US" if market == "us" else "India"
    for it in keep:
        w.writerow([word, it["name"], it["start"], it["end"], " ".join(it["stocks"]), it.get("drove", ""), it.get("notes", "")])
    out, need = sheet_themes(market, buf.getvalue(), prices, idx_prices, names, lambda m: None)
    meta = {(it["name"], it["start"]): it for it in keep}
    for r in out:
        it = meta.get((r["name"], r["start"]), {})
        r["src"] = "fd"
        r["year"] = it.get("year") or r["start"][:4]
        tf = it.get("_tf", {})
        for x in r["stocks"]:
            x["st2"] = tf.get(x["s"])
        r["stocks"] = r["stocks"][:12]   # the leaders (sorted by move)
    log(f"Theme Study finder {market}: {len(out)} runs ({', '.join(f'{y} {n}' for y, n in sorted(Counter(r['year'] for r in out).items()))}); "
        f"{dropped} dropped for fewer than {ST2_MIN} Stage 2 stocks")
    return out, need


def anchor(market, csv_text, prices, base, log, win=30):
    """For each sheet theme: the theme's own stocks as an equal-weight line divided by the benchmark; the new start is
    that line's lowest close within `win` trading days of the sheet's start, the new end its highest close after that
    within `win` trading days of the sheet's end."""
    import csv
    import io
    rows = list(csv.reader(io.StringIO(csv_text)))
    head = [c.strip().lower() for c in rows[0]]
    col = {k: head.index(k) for k in head if k}
    bd, bc = list(base["dates"]), np.asarray(base["close"], float)
    out = []
    for r in rows[1:]:
        if r[col["market"]].strip().lower() not in MARKET_WORDS[market]:
            continue
        a, b = _date(r[col["start"]]), _date(r[col["end"]])
        syms = [x for x in _symbols(r[col["stocks"]]) if x in prices]
        if not a or not b or len(syms) < 2:
            continue
        ia, ib = _bisect(bd, a) - 1, _bisect(bd, b) - 1
        lo, hi = max(1, ia - win), min(len(bd) - 1, ib + win)
        days = bd[lo - 1:hi + 1]
        rets = []
        for x in syms:
            p = prices[x]
            d, c = p["dates"], np.asarray(p["close"], float)
            pos = np.array([_bisect(d, k) - 1 for k in days])
            v = np.where(pos >= 0, c[np.clip(pos, 0, None)], np.nan)
            rets.append(v[1:] / v[:-1] - 1)
        m = np.nanmean(np.array(rets), 0)
        m = np.nan_to_num(m)
        ew = np.cumprod(1 + m)
        rel = ew / (bc[lo:hi + 1] / bc[lo - 1])
        s0, s1 = 0, min(len(rel) - 1, (ia - lo) + win)
        i0 = s0 + int(np.argmin(rel[s0:s1 + 1]))
        e0 = max(i0 + 1, (ib - lo) - win)
        if e0 > len(rel) - 1:
            continue
        i1 = e0 + int(np.argmax(rel[e0:]))
        out.append({"name": r[col["theme"]], "old": [a, b], "new": [days[1:][i0], days[1:][i1]],
                    "gain": round(float(rel[i1] / rel[i0] - 1), 3)})
    log(f"Theme Study {market}: re-anchored {len(out)} themes against the benchmark")
    return out


def _bisect(dates, day):
    import bisect
    return bisect.bisect_right(dates, day)
