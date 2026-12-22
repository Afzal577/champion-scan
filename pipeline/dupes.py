"""One stock, one row (his ask, 22 Dec 2026: "eliminate duplicate symbols").

Twelve Data keeps serving a stock's old ticker beside its current one after a rename, a merger or a move from the SME
board (HEG and HEGAM, HBLPOWER and HBLENGINE). Two symbols are one stock when their daily moves are the same on the days
both traded: compared date by date, so a missing day or a last bar that is a day behind doesn't hide a pair. The symbol
the exchange lists today is kept (NSE's and Nasdaq Trader's own lists); two symbols that are both listed today are never
merged (share classes, SPACs parked at $10)."""
import json
import os
import re

import numpy as np

DAYS = 60            # last market days compared
MIN_MOVES = 12       # days on which at least one of the two moved
SAME = 0.8           # share of those days with the same move ...
SAME_NAME = 0.45     # ... or this share when price level and name are the same too
TOL = 0.0006         # daily moves this close are the same move
BLIND_MOVES, BLIND_SAME = 25, 0.9   # stricter when the exchange's list can't be read

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"}
LISTS = {
    "in": [("https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv", ",", "", 1500),
           ("https://nsearchives.nseindia.com/emerge/corporates/content/SME_EQUITY_L.csv", ",", ".SM", 200)],
    "us": [("https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt", "|", "", 3000),
           ("https://www.nasdaqtrader.com/dynamic/symdir/otherlisted.txt", "|", "", 4000)],
}


def exchange_list(market, state_dir, log):
    """{symbol: company name} of everything the exchange lists today; the last good copy if it can't be read now."""
    path = os.path.join(state_dir, f"listed_{market}.json")
    out = {}
    try:
        import requests
        for url, sep, suffix, least in LISTS.get(market, []):
            r = requests.get(url, headers=UA, timeout=30)
            r.raise_for_status()
            part = {}
            for line in r.text.splitlines()[1:]:
                f = line.split(sep)
                if len(f) > 3 and f[0].strip() and not f[0].startswith("File Creation"):
                    part[f[0].strip() + suffix] = f[1].strip()
            if len(part) < least:
                raise ValueError(f"only {len(part)} rows")
            out.update(part)
        if out:
            os.makedirs(state_dir, exist_ok=True)
            with open(path, "w") as f:
                json.dump(out, f)
        return out
    except Exception as e:  # never stop the update for this
        log(f"Exchange list {market}: couldn't read it ({type(e).__name__}); using the last copy")
        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}


def pairs(prices, names, name_key):
    """[(a, b, same share, days that moved)] for symbols that trade as one stock."""
    syms = sorted(s for s, p in prices.items() if len(p["dates"]) >= MIN_MOVES)
    count = {}
    for s in syms:
        for d in prices[s]["dates"][-DAYS:]:
            count[d] = count.get(d, 0) + 1
    days = sorted(count)[-DAYS:]
    pos = {d: i for i, d in enumerate(days)}
    C = np.full((len(syms), len(days)), np.nan)
    for i, s in enumerate(syms):
        p = prices[s]
        for d, c in zip(p["dates"][-DAYS:], p["close"][-DAYS:]):
            if d in pos and c > 0:
                C[i, pos[d]] = c
    L = np.log(C)
    R = L[:, 1:] - L[:, :-1]
    keys = [tuple(name_key(names.get(s, ""))) for s in syms]
    out = []
    for i in range(len(syms) - 1):
        D = np.abs(R[i + 1:] - R[i])
        moved = np.isfinite(D) & ((np.abs(R[i + 1:]) > 1e-4) | (np.abs(R[i]) > 1e-4))
        n = moved.sum(1)
        same = (moved & (D < TOL)).sum(1) / np.maximum(n, 1)
        for k in np.flatnonzero((n >= MIN_MOVES) & (same >= SAME_NAME)):
            j = i + 1 + int(k)
            if same[k] < SAME:
                gap = np.abs(L[i] - L[j])
                if not keys[i] or keys[i] != keys[j] or np.nanmedian(gap) > 0.002:
                    continue
            out.append((syms[i], syms[j], float(same[k]), int(n[k])))
    return out


def clean_name(name):
    """Company name from an exchange list, without the share description Nasdaq adds."""
    name = name.split(" - ")[0]
    return re.sub(r",? (Class [A-Z] )?(Common|Ordinary) (Stock|Shares?)\b.*$", "", name).strip()


def drop(prices, stocks, name_key, listed, rank, log):
    """Removes every duplicate from prices. Returns {dropped symbol: kept symbol}. rank(symbol) orders symbols (lowest
    is kept) when the exchange's list doesn't settle it."""
    names = {s: (stocks.get(s) or {}).get("name", "") for s in prices}
    link = {}
    for a, b, same, n in pairs(prices, names, name_key):
        if a in listed and b in listed:
            continue
        if not listed and (same < BLIND_SAME or n < BLIND_MOVES):
            continue
        link.setdefault(a, set()).add(b)
        link.setdefault(b, set()).add(a)
    gone, seen = {}, set()
    for s in sorted(link):
        if s in seen:
            continue
        group, todo = set(), [s]
        while todo:
            x = todo.pop()
            if x not in group:
                group.add(x)
                todo.extend(link[x] - group)
        seen |= group
        live = [x for x in group if x in listed]
        if len(live) > 1:   # two listed stocks joined through an old ticker: leave them all alone
            log(f"Duplicate listing: {' '.join(sorted(group))} not merged, more than one is listed today")
            continue
        # not listed anywhere: the one with the newer last bar, then not an SME-board copy
        keep = live[0] if live else min(group, key=lambda x: (-int(prices[x]["dates"][-1].replace("-", "")), x.endswith(".SM"), rank(x)))
        for x in sorted(group - {keep}):
            prices.pop(x, None)
            gone[x] = keep
        if live and stocks.get(keep) and clean_name(listed[keep]):
            stocks[keep]["name"] = clean_name(listed[keep])   # Twelve Data often has the old or a wrong name here
        log(f"Duplicate listing: kept {keep}, dropped {' '.join(sorted(group - {keep}))}" + ("" if live else " (neither is on the exchange's list)"))
    return gone


def remember(market, state_dir, gone, prices):
    """{old symbol: current symbol} from this and earlier runs, so his watchlists and setups keep finding a renamed
    stock after Twelve Data stops serving the old ticker."""
    path = os.path.join(state_dir, f"renamed_{market}.json")
    try:
        with open(path) as f:
            m = json.load(f)
    except (OSError, ValueError):
        m = {}
    m.update(gone)
    with open(path, "w") as f:
        json.dump(m, f)
    out = {}
    for old in m:
        new, hops = old, 0
        while new in m and new not in prices and hops < 10:
            new, hops = m[new], hops + 1
        if old not in prices and new in prices:
            out[old] = new
    return out


def rename(obj, ren):
    """The same nested lists / dicts with old symbols replaced (exact strings only), for the sealed theme, peer and
    company-line files. A key already there under the current symbol wins."""
    if isinstance(obj, str):
        return ren.get(obj, obj)
    if isinstance(obj, list):
        return [rename(x, ren) for x in obj]
    if isinstance(obj, dict):
        out = {k: rename(v, ren) for k, v in obj.items() if k not in ren}
        for k, v in obj.items():
            if k in ren:
                out.setdefault(ren[k], rename(v, ren))
        return out
    return obj
