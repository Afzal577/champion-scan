#!/usr/bin/env python3
"""
Market Pulse data builder.

Downloads end-of-day prices from Twelve Data for every US (NASDAQ, NYSE,
NYSE American) or India (NSE) stock, works out each stock's relative
strength over 3, 6 and 12 months, and writes one encrypted data file
that the Market Pulse page reads.

Usage:
    python pipeline/build.py --market us
    python pipeline/build.py --market in

Environment variables:
    TWELVEDATA_API_KEY   your Twelve Data key (required)
    SITE_PASSWORD        password used to lock the data file (required
                         unless --no-encrypt)
    TD_CREDITS_PER_MIN   pace of requests; default 360 (Grow 377 plan)
    PROFILE_MINUTES      minutes per run allowed for fetching sector /
                         industry labels for new stocks; default 60
"""

import argparse
import base64
import datetime as dt
import gzip
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests

# ----------------------------------------------------------------------------
# Settings you may want to change
# ----------------------------------------------------------------------------

MARKETS = {
    "us": {
        "label": "US",
        # Twelve Data MIC code -> TradingView exchange prefix
        "mics": {"XNGS": "NASDAQ", "XNMS": "NASDAQ", "XNCM": "NASDAQ", "XNAS": "NASDAQ", "XNYS": "NYSE", "XASE": "AMEX"},
        # Twelve Data files most Nasdaq listings under the tier codes XNGS / XNMS / XNCM, not XNAS
        "exchanges": {"NASDAQ": "NASDAQ", "NYSE": "NYSE"},
        "currency": "USD",
        "value_divisor": 1e6,   # show average daily traded value in $ millions
        "value_unit": "$M",
        "min_price": 1.0,       # ignore stocks below $1
        "min_value": 1.0,       # ignore stocks trading under $1M a day (20-day avg)
        "group_min_value": 20,  # only stocks trading $20M+ a day count toward group RS, breadth and trend
    },
    "in": {
        "label": "India",
        "mics": {"XNSE": "NSE"},
        "currency": "INR",
        "value_divisor": 1e7,   # show average daily traded value in ₹ crores
        "value_unit": "₹ Cr",
        "min_price": 10.0,      # ignore stocks below ₹10
        "min_value": 0.5,       # ignore stocks trading under ₹0.5 Cr a day (20-day avg)
        "group_min_value": 10,  # only stocks trading ₹10 Cr+ a day count toward group RS, breadth and trend
    },
    "tw": {   # added 4 Dec 2026 (Afzal: "Try Taiwan"); taken off the page 5 Dec 2026 at his call. Kept here, unused,
              # in case he wants it back: no run builds it and the page doesn't publish it.
        "label": "Taiwan",
        # Twelve Data files Taipei Exchange (TPEx) stocks under XTAI too; taiwan_boards() sets TWSE / TPEX per stock
        "mics": {"XTAI": "TWSE"},
        "currency": "USD",      # traded value converted from NT$ to US$ at today's rate (see "fx")
        "fx": "TWD",
        "value_divisor": 1e6,   # replaced at run time by 1e6 x (NT$ per US$), so values are in $ millions
        "value_unit": "$M",
        "min_price": 10.0,      # ignore stocks below NT$10
        "min_value": 0.3,       # ignore stocks trading under $0.3M a day (20-day avg)
        "group_min_value": 5,   # only stocks trading $5M+ a day count toward groups (all rated stocks show, 5 Dec 2026)
        "boards": True,         # keep only TWSE / TPEx listed stocks (drops the emerging board)
    },
}

# Instrument types included in the universe
STOCK_TYPES = {"Common Stock", "REIT", "Depositary Receipt"}

# RS windows in trading days
WINDOWS = {"r5": 5, "r21": 21, "r42": 42, "r3": 63, "r6": 126, "r9": 189, "r12": 252}   # RS windows in daily bars
HIST_RS = {}   # RS 1-99 per window for every history day (T x N), kept for the A+ RS report

PRICE_START = "2021-01-01"  # daily prices from here (1 credit per stock however long the history)
HIST_START = "2022-01-01"   # first date for the "as of" view: needs a year of prices before it for RS 12M
SCAN_FLAGS = False         # Big movers / Volume shift calculations: off (his call, 5 Dec 2026; filters and badges removed)
HISTORY_BARS = 5000         # Twelve Data maximum; start_date decides the real length
PROFILE_REFRESH_DAYS = 120  # re-check a stock's sector / industry after this many days
STALE_DAYS = 7              # drop stocks whose last bar is this much older than the market's latest
IDLE_REFRESH_DAYS = 7       # stocks far below the liquidity floor are downloaded only this often (Afzal, 3 Dec 2026)
IDLE_VALUE = 0.3            # "far below": 20-day traded value under 30% of the rated floor ...
IDLE_PRICE = 0.5            # ... or price under half the price floor

# ----------------------------------------------------------------------------

BASE_URL = os.environ.get("TD_BASE_URL", "https://api.twelvedata.com").rstrip("/")
API_KEY = os.environ.get("TWELVEDATA_API_KEY", "")
CREDITS_PER_MIN = float(os.environ.get("TD_CREDITS_PER_MIN", "360"))
PROFILE_MINUTES = float(os.environ.get("PROFILE_MINUTES", "60"))
WORKERS = int(os.environ.get("TD_WORKERS", "8"))

STATE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "state")


def log(msg):
    print(f"[{dt.datetime.now(dt.timezone.utc):%H:%M:%S}] {msg}", flush=True)


class Pacer:
    """Spaces requests so we never exceed the plan's credits per minute."""

    def __init__(self, credits_per_min):
        self.interval = 60.0 / credits_per_min
        self.next_time = time.monotonic()
        self.lock = threading.Lock()

    def wait(self, credits):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_time)
            self.next_time = start + credits * self.interval
        delay = start - time.monotonic()
        if delay > 0:
            time.sleep(delay)


PACER = Pacer(CREDITS_PER_MIN)
SESSION = requests.Session()
STATS = {"requests": 0, "credits": 0, "errors": 0}
STATS_LOCK = threading.Lock()


class PlanError(Exception):
    pass


def td_get(path, params, credits=1, retries=6):
    """Call a Twelve Data endpoint. Returns parsed JSON, or None if the symbol has no data."""
    params = dict(params)
    params["apikey"] = API_KEY
    for attempt in range(retries):
        PACER.wait(credits)
        try:
            r = SESSION.get(f"{BASE_URL}{path}", params=params, timeout=30)
            data = r.json()
        except (requests.RequestException, ValueError) as e:
            log(f"  network problem on {path} {params.get('symbol', '')}: {e}; retrying")
            time.sleep(5 * (attempt + 1))
            continue
        with STATS_LOCK:
            STATS["requests"] += 1
            STATS["credits"] += credits
        if isinstance(data, dict) and data.get("status") == "error":
            code = data.get("code")
            if code == 429:  # out of credits for this minute
                time.sleep(20)
                continue
            if code == 401:
                raise PlanError("Twelve Data says the API key is invalid (401). Check the TWELVEDATA_API_KEY secret.")
            if code in (400, 404):
                return None
            if code == 403:
                with STATS_LOCK:
                    STATS["errors"] += 1
                return {"_forbidden": True, "message": data.get("message", "")}
            time.sleep(5 * (attempt + 1))
            continue
        return data
    with STATS_LOCK:
        STATS["errors"] += 1
    return None


# ----------------------------------------------------------------------------
# Steps
# ----------------------------------------------------------------------------

FUND_HINT = re.compile(r"(NIFTY|NIF|NEXT50|SENSEX|GOLD|SILVER|BANK|BNK|BETA|ADD|AXIS|BND|ETF|BEES|LIQUID)")


PREFERRED = re.compile(r"\.PR\.|-[A-Z]$|\.PR[A-Z]$")


def looks_like_fund(sym, name):
    """Twelve Data lists some NSE ETFs as common stock; their 'name' is just the symbol."""
    return name.strip().upper() == sym.upper() and bool(FUND_HINT.search(sym.upper()))


def fetch_universe(cfg):
    stocks = {}
    for mic in cfg["mics"]:
        data = td_get("/stocks", {"mic_code": mic})
        rows = (data or {}).get("data", []) if isinstance(data, dict) else []
        kept = 0
        for row in rows:
            if row.get("type") not in STOCK_TYPES:
                continue
            sym = row.get("symbol")
            if not sym or sym in stocks or looks_like_fund(sym, row.get("name", "")) or PREFERRED.search(sym):
                continue
            stocks[sym] = {"symbol": sym, "name": row.get("name", ""), "mic": mic}
            kept += 1
        log(f"Universe {mic}: {len(rows)} listed, {kept} stocks kept")
    # Safety net: also ask by exchange name, keeping each row's own MIC code
    for exch, prefix in cfg.get("exchanges", {}).items():
        data = td_get("/stocks", {"exchange": exch})
        rows = (data or {}).get("data", []) if isinstance(data, dict) else []
        kept = 0
        for row in rows:
            sym, mic = row.get("symbol"), row.get("mic_code") or ""
            if row.get("type") not in STOCK_TYPES or not sym or sym in stocks or not mic \
                    or looks_like_fund(sym, row.get("name", "")) or PREFERRED.search(sym):
                continue
            cfg["mics"].setdefault(mic, prefix)
            stocks[sym] = {"symbol": sym, "name": row.get("name", ""), "mic": mic}
            kept += 1
        log(f"Universe {exch} (by exchange name): {len(rows)} listed, {kept} more stocks kept")
    if not stocks:
        raise SystemExit("No stocks returned by Twelve Data /stocks. Check the API key and plan.")
    return stocks


TW_BOARD_URLS = {   # the exchanges' own open-data lists of listed stocks (codes only are used)
    "TWSE": "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL",
    "TPEX": "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes",
}


def taiwan_boards(stocks):
    """Tag each Taiwan stock TWSE or TPEX (TradingView prefixes) and drop the rest (emerging board,
    which IBKR doesn't trade). Lists are cached in state/ so a failed download reuses the last good one."""
    path = os.path.join(STATE_DIR, "tw_boards.json")
    try:
        cached = json.load(open(path))
    except (OSError, ValueError):
        cached = {}
    boards = {}
    for board, url in TW_BOARD_URLS.items():
        codes = []
        try:
            r = requests.get(url, timeout=60, headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"})
            for row in r.json():
                c = (row.get("Code") or row.get("SecuritiesCompanyCode") or "").strip()
                if c:
                    codes.append(c)
        except Exception as e:  # noqa: BLE001  (never stop the update for this)
            log(f"  {board} list download failed: {type(e).__name__}")
        if len(codes) < 300 and cached.get(board):
            log(f"  {board} list: using the saved copy ({len(cached[board])} codes)")
            codes = cached[board]
        boards[board] = codes
    if all(len(v) >= 300 for v in boards.values()):
        os.makedirs(STATE_DIR, exist_ok=True)
        json.dump(boards, open(path, "w"))
    if not all(boards.values()):
        log("  Taiwan board lists unavailable: keeping every stock, all tagged TWSE")
        return
    where = {c: b for b, cs in boards.items() for c in cs}
    n = {"TWSE": 0, "TPEX": 0, "dropped": 0}
    for sym in list(stocks):
        b = where.get(sym)
        if b:
            stocks[sym]["x"] = b
            n[b] += 1
        else:
            del stocks[sym]
            n["dropped"] += 1
    log(f"Taiwan boards: {n['TWSE']} TWSE, {n['TPEX']} TPEx, {n['dropped']} not listed on either (emerging board etc.) dropped")


BAD_BARS = [0]


def fetch_prices(stocks):
    out = {}
    forbidden = 0

    def one(sym, mic):
        data = td_get("/time_series", {
            "symbol": sym, "mic_code": mic, "interval": "1day",
            "start_date": PRICE_START, "outputsize": HISTORY_BARS, "order": "asc",
        })
        return sym, data

    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(one, s["symbol"], s["mic"]) for s in stocks.values()]
        for f in as_completed(futures):
            sym, data = f.result()
            done += 1
            if done % 500 == 0:
                log(f"  prices: {done}/{len(stocks)}")
            if not data:
                continue
            if data.get("_forbidden"):
                forbidden += 1
                continue
            values = data.get("values") or []
            if len(values) < 20:
                continue
            try:
                dates = [v["datetime"][:10] for v in values]
                close = np.array([float(v["close"]) for v in values])
                vol = np.array([float(v.get("volume") or 0) for v in values])
                opn = np.array([float(v.get("open") or v["close"]) for v in values])
                high = np.array([float(v.get("high") or v["close"]) for v in values])
                low = np.array([float(v.get("low") or v["close"]) for v in values])
            except (KeyError, ValueError, TypeError):
                continue
            good = np.isfinite(close) & (close > 0)
            if not good.all():
                BAD_BARS[0] += int((~good).sum())
                dates = [d for d, g in zip(dates, good) if g]
                close, vol, opn, high, low = close[good], vol[good], opn[good], high[good], low[good]
                if len(dates) < 20:
                    continue
            vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)
            opn, high, low = (np.where(np.isfinite(a), a, close) for a in (opn, high, low))
            out[sym] = {"dates": dates, "close": close, "volume": vol, "open": opn, "high": high, "low": low}
    if forbidden:
        log(f"  {forbidden} symbols were not available on this plan")
    if BAD_BARS[0]:
        log(f"  dropped {BAD_BARS[0]} daily bars with no usable close")
    log(f"Prices loaded for {len(out)} of {len(stocks)} stocks")
    return out


# Old tickers that Twelve Data still serves next to the current one (old -> current). Always dropped.
OLD_SYMBOLS = {
    "in": {"MOTHERSUMI": "MOTHERSON", "MINDAIND": "UNOMINDA", "GET&D": "GVT&D", "MEGASOFT": "SIGMAADV",
           "IBULHSGFIN": "SAMMAANCAP", "ADANITRANS": "ADANIENSOL", "AMARAJABAT": "ARE&M", "GMRINFRA": "GMRAIRPORT",
           "L&TFH": "LTF", "MCDOWELL.N": "UNITDSPR", "PVR": "PVRINOX", "TATAMOTORS": "TMPV", "RUCHI": "PATANJALI",
           "AMIORG": "ACUTAAS", "ALLSEC": "ALLDIGI", "IIFLSEC": "IIFLCAPS", "ATFL": "SUNDROP", "HIL": "BIRLANU",
           "COSMOFILMS": "COSMOFIRST", "RNAVAL": "SWANDEF", "ORTINLAB": "ORTINGLOBE",
           "AEGISCHEM": "AEGISLOG", "GLS": "ALIVUS", "GEPIL": "GVPIL", "LAXMIMACH": "LMW", "HEG": "HEGAM"},
    "us": {"WLTW": "WTW", "FBHS": "FBIN", "GPS": "GAP", "OFC": "CDP", "FLT": "CPAY", "SQ": "XYZ", "NYCB": "FLG",
           "PNM": "TXNM", "CNHI": "CNH", "KAR": "OPLN", "FI": "FISV", "CDEV": "PR", "OAS": "CHRD", "WETF": "WT",
           "SOI": "SEI", "GLT": "MAGN", "BK": "BNY", "METAM": "META", "GOOGM": "GOOGL", "TPX": "SGI", "TNP": "TEN", "BOWL": "LUCK", "CFX": "ENOV",
           "CECE": "CECO", "CSWI": "CSW", "LANC": "MZTI", "UCBI": "UCB", "MNMD": "DFTX",
           "IGT": "BRSL", "DRQ": "INVX", "USM": "AD", "EURN": "CMBT", "GCI": "TDAY", "PRMW": "PRMB", "NR": "NPKI",
           "KIND": "NXDR", "INPX": "XTIA"},
}


# Company names Twelve Data gets wrong (symbol -> correct name)
NAME_FIX = {"in": {"SBC": "SBC Exports Ltd"},
            "us": {"KKR": "KKR & Co. Inc.", "HBAN": "Huntington Bancshares Inc.", "A": "Agilent Technologies, Inc."}}


RENAMED = {}   # old symbol -> the current one, for this run's market (pipeline/dupes.py)


RATED = [0]


SMA_SCAN = (10, 20, 50, 100, 150, 200)
AVOL_DAYS = 20       # Avg Vol (AVOL) = average daily traded value over the last 20 days (his call, 7 Dec 2026; was 50)
SMA_RISE_CAP = 250   # "rising for N candles" is counted up to this
ADR_DAYS = 30        # ADR % window (his call, 6 Dec 2026)


def compute(stocks, prices, cfg):
    latest = max(p["dates"][-1] for p in prices.values())
    latest_d = dt.date.fromisoformat(latest)
    rows = []
    for sym, p in prices.items():
        last_d = dt.date.fromisoformat(p["dates"][-1])
        if (latest_d - last_d).days > STALE_DAYS:
            continue
        close, vol = p["close"], p["volume"]
        c = float(close[-1])
        if c < cfg["min_price"]:
            continue
        n50 = min(AVOL_DAYS, len(close))
        value = float(np.mean(close[-n50:] * vol[-n50:])) / cfg["value_divisor"]
        if not np.isfinite(value) or value < cfg["min_value"]:
            continue
        row = {
            "s": sym,
            "n": stocks[sym]["name"],
            "x": stocks[sym].get("x") or cfg["mics"][stocks[sym]["mic"]],
            "c": round(c, 2),
            "d1": round((c / float(close[-2]) - 1) * 100, 2) if len(close) > 1 and close[-2] else None,
            "w1": round((c / float(close[-6]) - 1) * 100, 2) if len(close) > 5 and close[-6] else None,   # Week %: last 5 trading days
            "v": round(value, 2),
        }
        # Turnover trend: average traded value of the last 50 days vs the last 200 days
        n200 = min(200, len(close))
        v200 = float(np.mean(close[-n200:] * vol[-n200:])) / cfg["value_divisor"]
        row["v200"] = round(v200, 2)
        for key, n in WINDOWS.items():
            row["_" + key] = (c / float(close[-1 - n]) - 1) if len(close) > n and close[-1 - n] > 0 else None
        # Daily SMAs for his scans, today only (his call, 6 Dec 2026: not in the history): ma<n> = % the close is above
        # the SMA, mu<n> = how many candles in a row the SMA has risen (each candle's SMA above the one before)
        cl = np.asarray(close, float)
        cs = np.concatenate([[0.0], np.cumsum(cl)])
        for n in SMA_SCAN:
            if len(cl) < n:
                continue
            sma = (cs[n:] - cs[:-n]) / n                      # SMA ending on each candle from the n-th on
            if sma[-1] > 0:
                row[f"ma{n}"] = round(float((c / sma[-1] - 1) * 100), 1)
            up = np.diff(sma[-(SMA_RISE_CAP + 1):]) > 0
            row[f"mu{n}"] = int(len(up) - (np.flatnonzero(~up)[-1] + 1)) if (~up).any() else int(len(up))
            if len(sma) <= SMA_RISE_CAP and bool(np.all(np.diff(sma) > 0)):
                row[f"mk{n}"] = 1   # risen on every candle since it began (a young SMA): the scan's "allow new" uses it
        # ADR %, today only (his call, 6 Dec 2026): the average of each day's high / low - 1 over the last 30 days
        if "high" in p and len(cl) >= ADR_DAYS:
            k = ADR_DAYS + 2                                   # bad-tick spikes cut the same way as on the charts
            n0 = CLIPPED[0]
            _, hi, lo, _ = clip_wicks(p["open"][-k:], p["high"][-k:], p["low"][-k:], close[-k:], "d", cfg.get("_market"))
            CLIPPED[0] = n0
            hi, lo = hi[-ADR_DAYS:], lo[-ADR_DAYS:]
            ok = lo > 0
            if ok.sum() >= ADR_DAYS // 2:
                row["adr"] = round(float(np.mean(hi[ok] / lo[ok] - 1) * 100), 1)
        rows.append(row)

    # Percentile rank 1-99 within the market, per window
    for key in WINDOWS:
        vals = [(i, r["_" + key]) for i, r in enumerate(rows) if r["_" + key] is not None]
        if not vals:
            continue
        idx = np.array([i for i, _ in vals])
        rets = np.array([v for _, v in vals])
        order = rets.argsort().argsort()  # 0 = weakest
        pct = (order + 1) / len(rets)
        rs = np.clip(np.rint(pct * 99), 1, 99).astype(int)
        for i, score in zip(idx, rs):
            rows[i][key] = int(score)
    for r in rows:
        for key in WINDOWS:
            r.setdefault(key, None)
            r.pop("_" + key, None)
    # RS is ranked against every rated stock; only stocks at or above the group floor are shown
    ranked = len(rows)
    RATED[0] = ranked
    # Every rated stock is shown (his call, 5 Dec 2026: RGTI Nov 2024 and MAHABANK Oct 2022 were under the
    # list floor just before their big moves). The floor (group_min_value) now only decides which stocks
    # count toward group RS and breadth; the page marks the others.
    log(f"Rated {ranked} stocks (after price / liquidity filters), all shown; {sum(1 for r in rows if r['v'] >= cfg['group_min_value'])} "
        f"at {cfg['group_min_value']}+ a day count toward groups; latest bar {latest}")
    # Is the latest day complete? Its volume vs each stock's median of the 20 days before (a partial day reads low)
    ratios = [float(p["volume"][-1]) / float(np.median(p["volume"][-21:-1]))
              for p in prices.values() if p["dates"][-1] == latest and len(p["volume"]) > 21 and np.median(p["volume"][-21:-1]) > 0]
    if ratios:
        r = np.array(ratios)
        log(f"Latest day check {latest}: {len(r)} stocks, volume vs 20-day median: median {np.median(r):.2f}, under 0.5x {np.mean(r < 0.5):.0%}")
    return rows, latest


def compute_history(prices, cfg, start=HIST_START):
    """RS 3M/6M/12M and 20-day traded value for every stock on every trading day since `start`,
    using exactly the rules of compute() as they would have applied on that day.
    Returns (days, syms, snaps); snaps[t] = dict(n=rated count, i=stock indexes shown, a/b/c=RS 3M/6M/12M (0 = none), v=value)."""
    syms = list(prices.keys())            # same order as compute(), so ties rank the same way
    count = {}
    for p in prices.values():
        for d in p["dates"]:
            if d >= start:
                count[d] = count.get(d, 0) + 1
    if not count:
        return [], syms, []
    busiest = max(count.values())
    days = sorted(d for d, c in count.items() if c >= 0.3 * busiest)   # market days, not odd one-stock dates
    day64 = np.array(days, dtype="datetime64[D]")
    T, N = len(days), len(syms)
    V = np.full((T, N), np.nan)
    DP = np.full((T, N), np.nan, np.float32)   # Day % and Week % (5 trading days) for the lists on past dates (his ask, 6 Dec 2026)
    WP = np.full((T, N), np.nan, np.float32)
    R = {k: np.full((T, N), np.nan) for k in WINDOWS}
    for j, sym in enumerate(syms):
        p = prices[sym]
        d64 = np.array(p["dates"], dtype="datetime64[D]")
        close = np.asarray(p["close"], float)
        val = close * np.asarray(p["volume"], float)
        pos = np.searchsorted(d64, day64, side="right") - 1      # last bar on or before each day
        ok = pos >= 0
        pc = np.clip(pos, 0, None)
        ok &= (day64 - d64[pc]).astype(int) <= STALE_DAYS
        c = close[pc]
        ok &= c >= cfg["min_price"]
        cs = np.concatenate([[0.0], np.cumsum(val)])
        n50 = np.minimum(AVOL_DAYS, pc + 1)
        v = (cs[pc + 1] - cs[pc + 1 - n50]) / n50 / cfg["value_divisor"]
        ok &= np.isfinite(v) & (v >= cfg["min_value"])   # same test as compute(): before rounding
        V[ok, j] = np.round(v[ok], 2)
        for arr, n in ((DP, 1), (WP, 5)):
            prev = close[np.clip(pc - n, 0, None)]
            good = ok & (pc - n >= 0) & (prev > 0)
            arr[good, j] = (c[good] / prev[good] - 1) * 100
        for key, n in WINDOWS.items():
            prev = close[np.clip(pc - n, 0, None)]
            good = ok & (pc - n >= 0) & (prev > 0)
            R[key][good, j] = c[good] / prev[good] - 1
    RS = {}
    for key in WINDOWS:
        out = np.zeros((T, N), np.int8)
        for t in range(T):
            idx = np.flatnonzero(~np.isnan(R[key][t]))
            if len(idx):
                order = R[key][t, idx].argsort().argsort()
                out[t, idx] = np.clip(np.rint((order + 1) / len(idx) * 99), 1, 99).astype(np.int8)
        RS[key] = out
        del R[key]
    HIST_RS.clear(); HIST_RS.update(RS)
    snaps = []
    for t in range(T):
        rated = ~np.isnan(V[t])
        shown = np.flatnonzero(rated)   # every rated stock (his call, 5 Dec 2026); groups use the floor on the page
        ri = np.array([], int)          # rated but not shown: none since every rated stock shows (kept for the format)
        snaps.append({"n": int(rated.sum()), "i": shown, "a": RS["r3"][t, shown], "b": RS["r6"][t, shown],
                      "c": RS["r12"][t, shown], "w": RS["r5"][t, shown], "m": RS["r21"][t, shown], "q": RS["r42"][t, shown], "j": RS["r9"][t, shown], "v": np.round(V[t, shown], 1),
                      "dp": np.round(DP[t, shown], 1), "wp": np.round(WP[t, shown], 1),
                      "ri": ri, "rr": np.stack([RS[k][t, ri] for k in ("r3", "r6", "r12", "r5", "r21", "r42")], 1)})
    log(f"History: {T} trading days from {days[0]} to {days[-1]}")
    return days, syms, snaps


STOCK_CHECKS = {"in": ["NEULANDLAB"], "us": []}
CHECK_DAYS = ["2023-04-03", "2023-05-02", "2023-05-15", "2023-05-31", "2023-06-15", "2023-07-03", "2023-08-01"]


def stock_check(market, stocks, prices, days, hsyms, snaps, cfg):
    """Check line for named stocks: why is a stock shown or hidden on past days?
    Prints yes / no, dates and day counts only (no prices or values in the public log)."""
    pos = {s: j for j, s in enumerate(hsyms)}
    for sym in STOCK_CHECKS.get(market, []):
        if sym not in stocks:
            log(f"Stock check {sym}: not in the Twelve Data list"); continue
        p = prices.get(sym)
        if not p:
            log(f"Stock check {sym}: in the list, but no prices loaded"); continue
        d = np.array(p["dates"])
        val = p["close"] * p["volume"] / cfg["value_divisor"]
        h1 = (d >= "2023-01-01") & (d < "2023-09-01")
        log(f"Stock check {sym}: bars from {d[0]} to {d[-1]}; Jan-Aug 2023: {int(h1.sum())} bars, {int(((p['volume'] == 0) & h1).sum())} with zero volume")
        for day in CHECK_DAYS:
            i = int(np.searchsorted(d, day, side="right")) - 1
            if i < 0:
                log(f"  {day}: no bar yet"); continue
            a50 = float(np.mean(val[max(0, i - 49):i + 1]))
            dmed = float(np.median(val[max(0, i - 49):i + 1]))
            log(f"  {day}: 50-day avg >= floor {'yes' if a50 >= cfg['group_min_value'] else 'no'}, "
                f">= half the floor {'yes' if a50 >= cfg['group_min_value'] / 2 else 'no'}; "
                f"typical (median) day >= floor {'yes' if dmed >= cfg['group_min_value'] else 'no'}")
        j = pos.get(sym)
        shown = [days[t] for t, x in enumerate(snaps) if j is not None and j in set(x["i"].tolist())]
        y23 = [x for x in shown if x.startswith("2023")]
        log(f"  shown in the as-of view on {len(shown)} days; first {shown[0] if shown else '-'}; "
            f"2023: {len(y23)} days, first {y23[0] if y23 else '-'}")


SPLIT_CHECKS = {"us": [("NVDA", "2024-06-10"), ("AVGO", "2024-07-15")], "in": [("BAJFINANCE", "2025-06-16"), ("HDFCBANK", "2025-08-27")]}


def _idle(p, cfg):
    """Far below the floors: not worth downloading every day."""
    c, v = np.asarray(p["close"], float), np.asarray(p["volume"], float)
    n = min(AVOL_DAYS, len(c))
    value = float(np.mean(c[-n:] * v[-n:])) / cfg["value_divisor"] if n else 0.0
    return (not np.isfinite(value)) or value < IDLE_VALUE * cfg["min_value"] or c[-1] < IDLE_PRICE * cfg["min_price"]


def fetch_prices_weekly(market, cfg, stocks):
    """Daily: download every stock except the idle ones saved at the last full download, which are reused
    as they were. Every IDLE_REFRESH_DAYS (or with FULL_PRICES=1): download everything and save the idle ones again.
    Twelve Data charges one credit per stock per request however many days come back, so this is what saves time."""
    import pickle
    path = os.path.join(STATE_DIR, f"prices_idle_{market}.pkl")
    today = dt.datetime.now(dt.timezone.utc).date()
    cache = None
    try:
        with open(path, "rb") as f:
            cache = pickle.load(f)
    except (OSError, ValueError, EOFError, pickle.UnpicklingError):
        cache = None
    full = (not cache or os.environ.get("FULL_PRICES") == "1"
            or (today - dt.date.fromisoformat(cache["full"])).days >= IDLE_REFRESH_DAYS)
    if full:
        prices = fetch_prices(stocks)
        idle = {sym: p for sym, p in prices.items() if _idle(p, cfg)}
        os.makedirs(STATE_DIR, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"full": today.isoformat(), "data": {sym: {k: (np.asarray(v, np.float32) if k != "dates" else list(v))
                                                                   for k, v in p.items()} for sym, p in idle.items()}}, f)
        log(f"Prices: full download of {len(prices)} stocks; {len(idle)} idle ones will be reused until the next full download")
        return prices
    reuse = {sym for sym in stocks if sym in cache["data"]}
    prices = fetch_prices({k: v for k, v in stocks.items() if k not in reuse})
    for sym in reuse:
        p = cache["data"][sym]
        prices[sym] = {k: (np.asarray(v, float) if k != "dates" else list(v)) for k, v in p.items()}
    log(f"Prices: downloaded {len(stocks) - len(reuse)} stocks, reused {len(reuse)} idle ones from the full download of {cache['full']}")
    return prices


# ---------------------------------------------------------------- weekly / monthly timeframes (4 Dec 2026)
# Daily prices start 2021; monthly bases (20-120 candles) and their advances need years more. Weekly and monthly
# candles from before then are downloaded once per stock (two credits) and kept in the private cache; later
# candles are built from the daily prices. The old part is rescaled to the daily prices where they overlap
# (splits since the download).
LONG_START = {"w": "2012-01-01", "m": "2001-01-01", "d": "2012-01-01"}   # daily added 6 Dec 2026 (his ask)
LONG_END = "2021-03-31"
LONG_PER_RUN = int(os.environ.get("LONG_PER_RUN") or "1500")   # stocks per run until every shown stock has it


def _parse_bars(values):
    try:
        dates = [v["datetime"][:10] for v in values]
        a = {k: np.array([float(v.get(k) or v["close"]) for v in values]) for k in ("open", "high", "low", "close")}
        a["volume"] = np.nan_to_num(np.array([float(v.get("volume") or 0) for v in values]))
    except (KeyError, ValueError, TypeError):
        return None
    good = np.isfinite(a["close"]) & (a["close"] > 0)
    if good.sum() < 3:
        return None
    return {"dates": [d for d, g in zip(dates, good) if g], **{k: x[good] for k, x in a.items()}}


def fetch_long(market, syms, stocks):
    """{symbol: {"w": bars or None, "m": bars or None}} for the given stocks, from the cache; up to LONG_PER_RUN
    missing ones are downloaded this run. Logs counts only."""
    import pickle
    path = os.path.join(STATE_DIR, f"long_{market}.pkl")
    try:
        with open(path, "rb") as f:
            cache = pickle.load(f)
    except (OSError, ValueError, EOFError, pickle.UnpicklingError):
        cache = {}
    todo = [s for s in syms if s in stocks and (s not in cache or "d" not in cache[s])][:LONG_PER_RUN]

    def one(sym):
        out, have = {}, cache.get(sym) or {}
        for tf, interval in (("w", "1week"), ("m", "1month"), ("d", "1day")):
            if tf in have:
                continue
            data = td_get("/time_series", {"symbol": sym, "mic_code": stocks[sym]["mic"], "interval": interval,
                                            "start_date": LONG_START[tf], "end_date": LONG_END, "outputsize": HISTORY_BARS, "order": "asc"})
            if data and data.get("_forbidden"):
                return sym, None            # try again next run
            vals = (data or {}).get("values") or []
            out[tf] = _parse_bars(vals) if vals else None   # none: listed after the window (Twelve Data says 400)
        return sym, out

    got = 0
    if todo:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for f in as_completed([pool.submit(one, s) for s in todo]):
                sym, out = f.result()
                if out is not None:
                    new = {tf: ({k: (np.asarray(v, np.float32) if k != "dates" else
                                     (np.array(v, dtype="datetime64[D]") if tf == "d" else v)) for k, v in b.items()} if b else None)
                           for tf, b in out.items()}
                    cache[sym] = {**(cache.get(sym) or {}), **new}
                    got += 1
        os.makedirs(STATE_DIR, exist_ok=True)
        with open(path + ".tmp", "wb") as f:
            pickle.dump(cache, f)
        os.replace(path + ".tmp", path)
    have = sum(1 for s in syms if s in cache)
    haved = sum(1 for s in syms if "d" in (cache.get(s) or {}))
    log(f"Long history {market}: {got} downloaded this run; {have} of {len(syms)} shown stocks have it, {haved} with daily before 2021")
    return cache


def _period_key(dates, tf):
    d = np.array(dates, dtype="datetime64[D]")
    if tf == "w":
        return (d.astype(np.int64) + 3) // 7           # Monday-based weeks
    return d.astype("datetime64[M]").astype(np.int64)


def with_old_daily(p, L):
    """The stock's daily prices with the cached daily candles from before them (2012 on) in front, rescaled to
    them where they overlap (splits since the download). Only for the chart files."""
    if not L or not len(L["dates"]):
        return p
    ld = np.datetime_as_string(np.asarray(L["dates"]), unit="D")
    first = p["dates"][0]
    keep = ld < first
    if not keep.any():
        return p
    pos = {d: i for i, d in enumerate(p["dates"][:120])}
    pairs = [(pos[d], i) for i, d in enumerate(ld) if d in pos]
    lc = np.asarray(L["close"], float)
    factor = float(np.median([p["close"][a] / lc[b] for a, b in pairs])) if pairs else 1.0
    if not np.isfinite(factor) or factor <= 0:
        factor = 1.0
    out = {"dates": [str(d) for d in ld[keep]] + list(p["dates"])}
    for k in ("open", "high", "low", "close"):
        out[k] = np.concatenate([np.asarray(L[k], float)[keep] * factor, np.asarray(p[k], float)])
    vol = np.asarray(L["volume"], float)[keep]
    out["volume"] = np.concatenate([vol / factor if not 0.8 < factor < 1.25 else vol, np.asarray(p["volume"], float)])
    return out


def tf_series(p, long_entry, tf):
    """Weekly or monthly candles for one stock: the cached old candles (before the daily prices start, rescaled
    to them) followed by candles built from the daily prices. Returns (bars dict, number of old candles)."""
    key = _period_key(p["dates"], tf)
    n = len(key)
    idx = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    last = np.r_[idx[1:] - 1, n - 1]
    bars = {"dates": [p["dates"][i] for i in idx], "open": np.asarray(p["open"], float)[idx],
            "high": np.maximum.reduceat(np.asarray(p["high"], float), idx), "low": np.minimum.reduceat(np.asarray(p["low"], float), idx),
            "close": np.asarray(p["close"], float)[last], "volume": np.add.reduceat(np.asarray(p["volume"], float), idx)}
    L = (long_entry or {}).get(tf)
    if not L or not len(L["dates"]):
        return bars, 0
    lk = _period_key(L["dates"], tf)
    dk = key[idx]
    first = dk[0]
    common, li, di = np.intersect1d(lk, dk[1:], return_indices=True)   # skip a possibly partial first period
    lc = np.asarray(L["close"], float)
    factor = float(np.median(bars["close"][1:][di] / lc[li])) if len(common) else 1.0
    if not np.isfinite(factor) or factor <= 0:
        factor = 1.0
    keep = lk < first
    if not keep.any():
        return bars, 0
    old = {k: np.asarray(L[k], float)[keep] * factor for k in ("open", "high", "low", "close")}
    vol = np.asarray(L["volume"], float)[keep]
    old["volume"] = vol / factor if not 0.8 < factor < 1.25 else vol
    out = {"dates": [d for d, k in zip(L["dates"], keep) if k] + bars["dates"]}
    for k in ("open", "high", "low", "close", "volume"):
        out[k] = np.concatenate([old[k], bars[k]])
    return out, int(keep.sum())


# ---- Big movers + volume shift on every history day (his ask, 4 Dec 2026: the filters on past dates too) ----
_HF = {}


def _hist_flags_one(j):
    """One stock: [(t, bits, sb, sbw, sbm, vm)] for the history days it was shown on. bits: 1 big mover (daily),
    2 weekly, 4 monthly, plus the volume grade << 3. Weekly / monthly use the last completed week / month on or
    before the day (no peeking at the rest of the current week); the latest day uses its partial period, as live."""
    import aplus
    sym = _HF["syms"][j]
    pr = _HF["prices"].get(sym)
    if not pr or len(pr["close"]) < aplus.MIN_BARS + 5:
        return j, []
    fd = _HF["feats"].get(sym)
    if fd:
        f, d64 = fd
    else:
        f = aplus.arrays(pr["open"], pr["high"], pr["low"], pr["close"], pr["volume"])
        d64 = np.array(pr["dates"], dtype="datetime64[D]")
    day64 = _HF["day64"]
    k = np.searchsorted(d64, day64)
    kc = np.clip(k, 0, len(d64) - 1)
    ok = (k < len(d64)) & (d64[kc] == day64) & _HF["shown"][:, j]
    ts = np.flatnonzero(ok)
    if not len(ts):
        return j, []
    bs = kc[ts]
    vgs = aplus.vol_shift_many(f["v"], f["h"], [int(b) + 1 for b in bs])
    tfres = {}
    for tf in ("w", "m"):
        try:
            bars, n_old = tf_series(pr, _HF["longd"].get(sym), tf)
            if len(bars["dates"]) < 10:
                continue
            ft = aplus.arrays(bars["open"], bars["high"], bars["low"], bars["close"], bars["volume"])
            key = _period_key(pr["dates"], tf)
            last = np.r_[np.flatnonzero(key[1:] != key[:-1]), len(key) - 1]
            lastd = np.concatenate([np.array(bars["dates"][:n_old], dtype="datetime64[D]"),
                                    np.array(pr["dates"], dtype="datetime64[D]")[last]])
            kk = np.searchsorted(lastd, day64[ts], side="right") - 1
            memo = {}
            for i, q in enumerate(kk):
                q = int(q)
                if q < 0:
                    continue
                if q not in memo:
                    memo[q] = aplus.strength(ft, q, tf)
                tfres.setdefault(tf, {})[i] = memo[q]
        except Exception:
            continue
    out = []
    for i, (t, b) in enumerate(zip(ts, bs)):
        st = aplus.strength(f, int(b))
        bits, sb = 0, -1
        if st["ok"]:
            bits |= 1
            sb = int(st["base"]) if st["base"] is not None else -1
        sx = {"w": -1, "m": -1}
        for tf, bit in (("w", 2), ("m", 4)):
            r = tfres.get(tf, {}).get(i)
            if r and r["ok"]:
                bits |= bit
                sx[tf] = int(r["base"]) if r["base"] is not None else -1
        vm = 0.0
        if vgs[i] and vgs[i][0]:
            bits |= vgs[i][0] << 3
            vm = round(vgs[i][1], 1) if vgs[i][1] < 1000 else 999
        if bits:
            out.append((int(t), bits, sb, sx["w"], sx["m"], vm))
    return j, out


def hist_flags(prices, days, syms, snaps, feats, longd):
    """Adds snaps[t]["f"] = [[stock, bits, sb, sbw, sbm, vm]] for every history day (see _hist_flags_one).
    Runs on all CPU cores; logs counts and time only."""
    import concurrent.futures as cf
    import multiprocessing as mp
    t0 = time.time()
    T = len(days)
    shown = np.zeros((T, len(syms)), bool)
    for t, x in enumerate(snaps):
        shown[t, x["i"]] = True
    _HF.update(syms=syms, prices=prices, feats=feats or {}, longd=longd or {}, shown=shown,
               day64=np.array(days, dtype="datetime64[D]"))
    for x in snaps:
        x["f"] = []
    js = [int(j) for j in np.flatnonzero(shown.any(0))]
    workers = max(1, min(os.cpu_count() or 1, 8))
    try:
        with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            results = list(ex.map(_hist_flags_one, js, chunksize=16))
    except Exception as e:   # no fork / pool trouble: one core
        log(f"History flags on one core ({type(e).__name__})")
        results = [_hist_flags_one(j) for j in js]
    n = 0
    for j, rows in results:
        for t, bits, sb, sbw, sbm, vm in rows:
            snaps[t]["f"].append([j, bits, sb, sbw, sbm, vm])
            n += 1
    _HF.clear()
    last = snaps[-1]["f"] if snaps else []
    log(f"History flags: {len(js)} stocks x {T} days in {(time.time() - t0) / 60:.1f} min on {workers} cores | "
        f"latest day: big movers {sum(1 for r in last if r[1] & 1)}, volume exceptional {sum(1 for r in last if (r[1] >> 3) == 2)}, "
        f"clear {sum(1 for r in last if (r[1] >> 3) == 1)}")


NICE_SPLITS = [1.25, 4 / 3, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 20, 25, 50, 100]


def drop_holiday_bars(market, prices):
    """Twelve Data puts a flat, zero-volume filler bar on exchange holidays for some stocks (GLAND on 26 June 2026,
    TCS on 1 May 2026) while most have no bar at all, so charts disagreed (his report, 17 Dec 2026). A date on which
    under 10% of the stocks with a bar that day actually traded is a holiday: its bars are dropped from every stock."""
    from collections import Counter
    have, traded = Counter(), Counter()
    for p in prices.values():
        v = np.asarray(p["volume"], float)
        for d, x in zip(p["dates"], v):
            have[d] += 1
            if x > 0:
                traded[d] += 1
    days = sorted(have)
    hol = set()
    for i, d in enumerate(days[:-1]):   # never the newest day: it may be still filling in
        ref = float(np.median([have[x] for x in days[max(0, i - 5):i + 6]]))   # stocks normally trading around then
        if ref >= 50 and traded[d] < 0.10 * ref:
            hol.add(d)
    if not hol:
        log(f"Holiday filler bars {market}: none")
        return
    bars = 0
    for p in prices.values():
        keep = np.array([d not in hol for d in p["dates"]])
        if keep.all():
            continue
        bars += int((~keep).sum())
        p["dates"] = [d for d, k in zip(p["dates"], keep) if k]
        for k in ("open", "high", "low", "close", "volume"):
            p[k] = np.asarray(p[k])[keep]
    log(f"Holiday filler bars {market}: dropped {bars} bars on {len(hol)} holiday dates ({', '.join(sorted(hol)[-12:])})")


def fix_splits(market, prices):
    """India only: NSE circuit limits cap a day's move at 20%, so a gap of 30%+ from one close to the next open is a
    split / bonus the data didn't adjust (his MOTILALOFS weekly chart, 11 Dec 2026: 1,241 then 315). Earlier
    prices are divided by the ratio (the nearest common split ratio when within 8%), volumes multiplied."""
    if market != "in":
        return
    fixed = []
    for sym, p in prices.items():
        c, o = np.asarray(p["close"], float), np.asarray(p["open"], float)
        if len(c) < 3:
            continue
        ds = np.array(p["dates"], dtype="datetime64[D]")
        for i in range(1, len(c)):
            if not (c[i - 1] > 0 and o[i] > 0 and c[i] > 0) or (ds[i] - ds[i - 1]).astype(int) > 30:
                continue
            r1, r2 = c[i - 1] / o[i], c[i - 1] / c[i]
            if not ((r1 > 1.45 and r2 > 1.45) or (r1 < 1 / 1.45 and r2 < 1 / 1.45)):
                continue
            r = r1 if r1 > 1 else 1 / r1
            nice = min(NICE_SPLITS, key=lambda x: abs(x / r - 1))
            f = nice if abs(nice / r - 1) < 0.08 else r
            f = f if r1 > 1 else 1 / f
            for k in ("open", "high", "low", "close"):
                a = np.asarray(p[k], float).copy(); a[:i] /= f; p[k] = a
            v = np.asarray(p["volume"], float).copy(); v[:i] *= f; p["volume"] = v
            c, o = np.asarray(p["close"], float), np.asarray(p["open"], float)
            fixed.append(f"{sym} {p['dates'][i]} 1:{round(f, 2) if f >= 1 else round(1 / f, 2)}")
    log(f"Unadjusted splits fixed {market}: {len(fixed)}" + (f" ({'; '.join(fixed[:40])})" if fixed else ""))


def split_check(market, prices):
    """Check line for known splits: are older prices adjusted, and does traded value run on smoothly?
    Prints yes / no only (no prices or values in the public log)."""
    for sym, day in SPLIT_CHECKS.get(market, []):
        p = prices.get(sym)
        if not p:
            log(f"Split check {sym}: not loaded"); continue
        i = int(np.searchsorted(np.array(p["dates"]), day))
        if i < 25 or i + 25 > len(p["dates"]):
            log(f"Split check {sym}: not enough bars"); continue
        c, val = p["close"], p["close"] * p["volume"]
        price_ok = 0.6 < c[i] / c[i - 1] < 1.6
        r = float(np.mean(val[i:i + 20]) / max(np.mean(val[i - 20:i]), 1e-9))
        log(f"Split check {sym} around {day}: prices adjusted {'yes' if price_ok else 'NO'}, traded value continuous {'yes' if 0.4 < r < 2.5 else 'NO'}")


def write_history(market, days, syms, snaps, info, password, encrypted=True):
    """hist_<market>/u.json: dates and the stocks that were shown on any day (names, labels, themes);
    hist_<market>/YYYY-MM.json: that month's daily snapshots. Same encryption as the chart files."""
    import shutil
    final_dir = os.path.join(STATE_DIR, f"hist_{market}")
    tmp_dir = final_dir + "_new"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir)
    salt = os.urandom(16)
    key = derive_key(password, salt) if encrypted else None
    with open(os.path.join(tmp_dir, "key.json"), "w") as f:
        json.dump({"v": 1, "iter": ITERATIONS, "salt": b64(salt), "encrypted": encrypted}, f)

    def put(name, obj):
        body = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode()
        if encrypted:
            iv, ct = seal(key, body)
            obj = {"iv": b64(iv), "data": b64(ct)}
        with open(os.path.join(tmp_dir, name), "w") as f:
            json.dump(obj, f, separators=(",", ":"))

    used = np.unique(np.concatenate([x["i"] for x in snaps])) if snaps else np.array([], int)
    remap = np.full(len(syms), -1, int)
    remap[used] = np.arange(len(used))
    # rated-only stocks (under the list floor on a day): symbols only, in rx; days carry r: [[rx index, r3, r6, r12, r5, r21, r42]]
    rused = np.unique(np.concatenate([x["ri"] for x in snaps if "ri" in x] or [np.array([], int)]))
    rmap = np.full(len(syms), -1, int)
    rmap[rused] = np.arange(len(rused))
    put("u.json", {"days": days, "stocks": [info[syms[j]] for j in used], "rx": [syms[j] for j in rused]})
    months = {}
    for day, x in zip(days, snaps):
        m = months.setdefault(day[:7], {})
        m[day] = {"n": x["n"], "i": remap[x["i"]].tolist(), "a": x["a"].tolist(), "b": x["b"].tolist(),
                  "c": x["c"].tolist(), "w": x["w"].tolist(), "m": x["m"].tolist(), "q": x["q"].tolist(), "j": x["j"].tolist(), "v": x["v"].tolist(),
                  "dp": [None if not np.isfinite(z) else round(float(z), 1) for z in x["dp"]],
                  "wp": [None if not np.isfinite(z) else round(float(z), 1) for z in x["wp"]]}
        for hk in ("k", "kd", "kb", "kw", "kgw"):   # Big Gainers / Big Losers / Base Watch daily, weekly / Big Gainers Weekly that day (stock indices; [] = scanned, none)
            if hk in x:
                m[day][hk] = remap[np.asarray(x[hk], int)].tolist()
        for hk in ("kbx", "kwx"):   # Base Watch: [base length in weeks, % under the high] alongside kb / kw
            if hk in x:
                m[day][hk] = x[hk]
        if "f" in x:     # big movers / volume shift that day: [stock, bits, sb, sbw, sbm, vm] (see hist_flags)
            m[day]["f"] = [[int(remap[j]), bits, sb, sbw, sbm, vm] for j, bits, sb, sbw, sbm, vm in x["f"]]
        if "ri" in x and len(x["ri"]):   # rated, under the list floor: RS for replayed charts only
            m[day]["r"] = [[int(rmap[j])] + [int(q) for q in rr] for j, rr in zip(x["ri"], x["rr"])]
    for month, body in months.items():
        put(f"{month}.json", body)
    # every Setup of the history in one small file, for Review Setups: {day: [[stock, label, score]]}
    shutil.rmtree(final_dir, ignore_errors=True)
    os.rename(tmp_dir, final_dir)
    log(f"Wrote history: {len(used)} stocks, {len(rused)} rated-only (chart RS), {len(days)} days in {len(months)} month files")
    return [syms[j] for j in used]


def load_profiles(market):
    path = os.path.join(STATE_DIR, f"profiles_{market}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_profiles(market, profiles):
    os.makedirs(STATE_DIR, exist_ok=True)
    path = os.path.join(STATE_DIR, f"profiles_{market}.json")
    with open(path, "w") as f:
        json.dump(profiles, f, separators=(",", ":"))


_ABBR = r"(?:Inc|Corp|Co|Cos|Ltd|Plc|PLC|No|Nos|St|Mr|Dr|Jr|Sr|Bros|Pvt|Bhd|Pte|approx|vs|etc|U\.S|S\.A|N\.V|L\.P|e\.g|i\.e)"


def one_line(text, limit=230):
    """The first sentence of a company description (two if the first is very short), cut at `limit` characters,
    so the chart can show what the company does in one line (his ask, 5 Dec 2026)."""
    t = " ".join((text or "").split())
    if not t:
        return ""
    ends = [m.start() + 1 for m in re.finditer(r"\.\s+(?=[A-Z0-9])", t)
            if not re.search(r"(?:\b" + _ABBR + r"|\b[A-Z])$", t[:m.start()])]
    ends.append(len(t))
    out = t[:ends[0]] if ends else t
    if ends and len(out) < 90 and len(ends) > 1 and ends[1] <= limit:
        out = t[:ends[1]]
    if len(out) > limit:
        out = out[:limit].rsplit(" ", 1)[0].rstrip(",;:-") + "…"
    return out


def update_descriptions(market, rows, stocks, profiles, minutes):
    """One-line company descriptions for rated stocks that have none yet, busiest first (Twelve Data /profile,
    10 credits each). Only on runs that ask for it, so the daily runs stay quick."""
    need = [r["s"] for r in sorted(rows, key=lambda r: -r["v"]) if "d" not in (profiles.get(r["s"]) or {})]
    if not need or minutes <= 0:
        log(f"Descriptions: {sum(1 for r in rows if (profiles.get(r['s']) or {}).get('d'))} of {len(rows)} rated stocks have one; {len(need)} to fetch")
        return profiles
    deadline = time.monotonic() + minutes * 60
    log(f"Fetching descriptions for up to {len(need)} stocks ({minutes:.0f} min budget)")
    today = dt.date.today().isoformat()
    got = blank = forbidden = 0

    def one(sym):
        if time.monotonic() > deadline:
            return sym, "skip"
        return sym, td_get("/profile", {"symbol": sym, "mic_code": stocks[sym]["mic"]}, credits=10)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for f in as_completed([pool.submit(one, x) for x in need]):
            sym, data = f.result()
            if data == "skip":
                continue
            if isinstance(data, dict) and data.get("_forbidden"):
                forbidden += 1
                continue
            data = data or {}
            p = profiles.setdefault(sym, {"sec": "", "ind": "", "t": today})
            p["d"] = one_line(data.get("description"))
            if not p.get("sec") and (data.get("sector") or "").strip():
                p["sec"], p["ind"], p["t"] = data["sector"].strip(), (data.get("industry") or "").strip(), today
            got += 1
            blank += not p["d"]
            if got % 250 == 0:
                save_profiles(market, profiles)
    save_profiles(market, profiles)
    have = sum(1 for r in rows if (profiles.get(r["s"]) or {}).get("d"))
    log(f"Descriptions fetched this run: {got} ({blank} empty); {have} of {len(rows)} rated stocks have one"
        + (f"; {forbidden} not on plan" if forbidden else ""))
    return profiles


def update_profiles(market, rows, stocks, profiles, minutes):
    """Fetch sector / industry for stocks that don't have it yet, most liquid first."""
    today = dt.date.today()
    need = []
    for r in sorted(rows, key=lambda r: -r["v"]):
        p = profiles.get(r["s"])
        if p is None:
            need.append(r["s"])
        else:
            age = (today - dt.date.fromisoformat(p.get("t", "2000-01-01"))).days
            # retry blanks after 30 days, refresh labels after PROFILE_REFRESH_DAYS
            if (not p.get("sec") and age > 30) or age > PROFILE_REFRESH_DAYS:
                need.append(r["s"])
    if not need:
        log("All rated stocks already have sector / industry labels")
        return profiles
    deadline = time.monotonic() + minutes * 60
    log(f"Fetching sector / industry for up to {len(need)} stocks ({minutes:.0f} min budget)")
    fetched = 0
    forbidden = 0

    def one(sym):
        if time.monotonic() > deadline:
            return sym, "skip"
        return sym, td_get("/profile", {"symbol": sym, "mic_code": stocks[sym]["mic"]}, credits=10)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for f in as_completed([pool.submit(one, s) for s in need]):
            sym, data = f.result()
            if data == "skip":
                continue
            if isinstance(data, dict) and data.get("_forbidden"):
                forbidden += 1
                continue
            data = data or {}
            profiles[sym] = {
                "sec": (data.get("sector") or "").strip(),
                "ind": (data.get("industry") or "").strip(),
                "t": today.isoformat(),
                "d": one_line(data.get("description")),
            }
            fetched += 1
            if fetched % 250 == 0:
                save_profiles(market, profiles)
    save_profiles(market, profiles)
    left = sum(1 for r in rows if r["s"] not in profiles)
    log(f"Labels fetched this run: {fetched}; still unlabelled: {left}" + (f"; {forbidden} not on plan" if forbidden else ""))
    return profiles



# ----------------------------------------------------------------------------
# Themes
# ----------------------------------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME_DROP = {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "PLC", "HOLDINGS", "HOLDING", "HLDGS",
             "GROUP", "THE", "SA", "NV", "AG", "AB", "SE", "ADR", "SPON", "SPONSORED", "CLASS", "CL", "A", "B", "C",
             "INTL", "INTERNATIONAL", "ORD", "SHS", "REG", "THE", "AND", "OF", "N", "V", "S"}


def name_key(name):
    words = "".join(ch if ch.isalnum() else " " for ch in (name or "").upper()).split()
    words = [w for w in words if w not in NAME_DROP]
    return words[:2]


THEME_KEY = os.path.join(STATE_DIR, "theme_key.pem")


def nifty500(etf):
    """Nifty 500 daily closes: the sealed index history, carried forward day by day with the MONIFTY500 ETF's moves
    (the ETF only listed in October 2023, so it can't cover the earlier years on its own)."""
    import bisect
    path = os.path.join(ROOT, "data", "nifty500.sealed.json")
    h = None
    if os.path.exists(path):
        try:
            h = unseal(path, ensure_theme_key())
        except Exception as e:
            log(f"Nifty 500 history couldn't be opened ({type(e).__name__})")
    if not h:
        return etf
    dates, close = list(h["dates"]), [float(c) for c in h["close"]]
    if etf and len(etf["dates"]) > 1:
        d, c = etf["dates"], np.asarray(etf["close"], float)
        i = bisect.bisect_right(d, dates[-1]) - 1
        if i >= 0:
            for j in range(i + 1, len(d)):
                if c[j - 1] > 0 and np.isfinite(c[j]):
                    close.append(close[-1] * c[j] / c[j - 1])
                    dates.append(d[j])
    return {"dates": dates, "close": np.asarray(close)}


def ensure_theme_key():
    """Private key for the sealed theme files. Kept only in the run's private cache (state/).
    The public half is printed in the log so new theme files can be sealed for it."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    if os.path.exists(THEME_KEY):
        key = serialization.load_pem_private_key(open(THEME_KEY, "rb").read(), password=None)
    else:
        os.makedirs(STATE_DIR, exist_ok=True)
        key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
        with open(THEME_KEY, "wb") as f:
            f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        log("Created a new theme key; theme files must be sealed for the public key below")
    pub = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    print("THEME_PUBLIC_KEY_BEGIN\n" + pub.decode().strip() + "\nTHEME_PUBLIC_KEY_END", flush=True)
    return key


def unseal(path, key):
    import hashlib
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    box = json.load(open(path))
    pub = key.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    if box.get("fp") != hashlib.sha256(pub).hexdigest()[:16]:
        log(f"{os.path.basename(path)} was sealed for a different key; re-seal it for the current public key")
        return None
    aes = key.decrypt(base64.b64decode(box["k"]), padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    plain = AESGCM(aes).decrypt(base64.b64decode(box["iv"]), base64.b64decode(box["data"]), None)
    out = json.loads(gzip.decompress(plain))
    if RENAMED:   # hand-made files may still use a stock's old symbol
        import dupes
        out = dupes.rename(out, RENAMED)
    return out


def load_theme_defs(market):
    """Returns [{id, name, group, members: [(symbol, ibkr_name, isin, core)]}].
    Source: data/themes_<market>.sealed.json (encrypted) or a plain local copy for testing."""
    plain = os.path.join(ROOT, "data", f"themes_{market}.json")
    sealed = os.path.join(ROOT, "data", f"themes_{market}.sealed.json")
    data = None
    if os.path.exists(plain):
        import dupes
        data = dupes.rename(json.load(open(plain)), RENAMED)
    elif os.path.exists(sealed):
        try:
            data = unseal(sealed, ensure_theme_key())
        except Exception as e:  # never let themes stop the price update
            log(f"Could not open {os.path.basename(sealed)}: {e}")
    else:
        ensure_theme_key()
    if not data:
        return []
    return [{"id": t["id"], "name": t["name"], "group": t["group"],
             "members": [(m[0], m[1], m[2], int(m[3])) for m in t["members"]]} for t in data["themes"]]


def match_themes(market, rows, stocks):
    """Attach theme memberships to rated stocks. Returns the theme list for the page."""
    defs = load_theme_defs(market)
    dump = os.environ.get("DUMP_UNTAGGED") == "1"
    if os.environ.get("DUMP_UNTAGGED") == "names":   # for writing company lines (his ask, 9 Dec 2026): symbol and name only
        floor = MARKETS[market]["group_min_value"]
        for r in sorted(rows, key=lambda r: -(r["v"] or 0)):
            if (r["v"] or 0) >= floor:
                print(f"NAME|{r['s']}|{stocks[r['s']]['name']}", flush=True)
    if not defs:
        if dump:
            dump_untagged(rows, stocks)
        return []
    rated = {r["s"]: i for i, r in enumerate(rows)}
    by_key = {}
    for r in rows:
        k = tuple(name_key(stocks[r["s"]]["name"]))
        if k:
            by_key.setdefault(k, []).append(r["s"])
    by_prefix = {}
    for sym in rated:
        by_prefix.setdefault(sym[:9], []).append(sym)

    def resolve(sym, nm, isin):
        sym = (sym or "").replace(" ", ".")
        nk = tuple(name_key(nm)) if nm else ()
        home = isin[:2] if isin else ""
        if sym in rated:
            if not nm or home in ("US", "IN") or not nk or tuple(name_key(stocks[sym]["name"]))[:1] == nk[:1]:
                return sym
        if market == "in" and len(sym) >= 8:
            cands = [c for c in by_prefix.get(sym[:9], []) if c.startswith(sym)]
            if len(cands) == 1:
                return cands[0]
        if nk and len(nk) >= 1:
            cands = by_key.get(nk, [])
            if len(cands) == 1:
                return cands[0]
        return None

    out = []
    unmatched = 0
    for d in defs:
        seen = {}
        for sym, nm, isin, level in d["members"]:
            if level < 1:
                continue  # exposure only: not a member
            if market == "us" and isin[:2] not in ("US", "") and not isin.startswith("US-"):
                pass  # foreign listing: only kept if it resolves to a US-listed stock below
            s = resolve(sym, nm, isin)
            if s is None:
                unmatched += 1
                if dump:
                    print(f"UNMATCHED|{d['id']}|{sym}", flush=True)
                continue
            seen[s] = max(seen.get(s, 0), level)
        if len(seen) < 2:
            continue
        ti = len(out)
        out.append({"id": d["id"], "name": d["name"], "group": d["group"]})
        for s, level in seen.items():
            rows[rated[s]].setdefault("th", []).append([ti, level])  # 2 = primary business, 1 = secondary
    if market == "in":   # check line: which hotel names set the group numbers (symbols only)
        for ti, t in enumerate(out):
            if t["name"].startswith("Hotels"):
                liq = sorted((r for r in rows if any(x[0] == ti for x in r.get("th", [])) and r["v"] >= MARKETS["in"]["group_min_value"]), key=lambda r: -r["v"])
                log(f"Check {t['name']}: liquid members {' '.join(r['s'] for r in liq)}")
    tagged = sum(1 for r in rows if r.get("th"))
    log(f"Themes: {len(out)} themes with 2+ rated stocks; {tagged} of {len(rows)} stocks tagged; {unmatched} theme members not rated/unmatched")
    if dump:
        dump_untagged(rows, stocks)
    return out


def dump_untagged(rows, stocks):
    """One-off helper for theme tagging: symbol and company name only, most liquid first."""
    for r in sorted(rows, key=lambda r: -(r["v"] or 0)):
        if not r.get("th"):
            print(f"UNTAGGED|{r['s']}|{stocks[r['s']]['name']}", flush=True)


ITERATIONS = 250_000


def b64(b):
    return base64.b64encode(b).decode()


def derive_key(password, salt, iterations=ITERATIONS):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    return PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=iterations).derive(password.encode())


def seal(key, payload_bytes):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    iv = os.urandom(12)
    return iv, AESGCM(key).encrypt(iv, gzip.compress(payload_bytes), None)


def encrypt(payload_bytes, password):
    salt = os.urandom(16)
    iv, ct = seal(derive_key(password, salt), payload_bytes)
    return {"v": 1, "iter": ITERATIONS, "salt": b64(salt), "iv": b64(iv), "data": b64(ct)}


# Index charts (his ask, 10 Dec 2026). Twelve Data lists the NSE indices but gives no prices for them on this plan
# (probe, 10 Dec 2026), and no US index at all. India: the real index from NSE's own index history (his ask,
# 10 Dec 2026: "We do not want ETF charts"), the ETF only if NSE gives nothing. US: the ETF that tracks the index.
INDEX_CHARTS = {
    "us": [("SPY", "ARCX", "S&P 500"), ("QQQ", "XNMS", "Nasdaq 100"), ("IWM", "ARCX", "Russell 2000"), ("DIA", "ARCX", "Dow Jones")],
    "in": [("MONIFTY500", "XNSE", "Nifty 500"), ("NIFTYBEES", "XNSE", "Nifty 50"), ("HDFCSML250", "XNSE", "Nifty Smallcap 250"),
           ("MID150BEES", "XNSE", "Nifty Midcap 150"), ("JUNIORBEES", "XNSE", "Nifty Next 50"), ("BANKBEES", "XNSE", "Nifty Bank")],
}
NSE_INDEX = {"Nifty 500": ("NIFTY500", "NIFTY 500"), "Nifty 50": ("NIFTY50", "NIFTY 50"),
             "Nifty Smallcap 250": ("NIFTYSMLCAP250", "NIFTY SMALLCAP 250"), "Nifty Midcap 150": ("NIFTYMIDCAP150", "NIFTY MIDCAP 150"),
             "Nifty Next 50": ("NIFTYNEXT50", "NIFTY NEXT 50"), "Nifty Bank": ("NIFTYBANK", "NIFTY BANK")}
NSE_HIST = "https://www.nseindia.com/api/historicalOR/indicesHistory?indexType={name}&from={a}&to={b}"
NSE_WINDOW = 60          # days per request (NSE allows up to 365 but returns at most ~70 rows)
NSE_BACKFILL = 80        # older windows per index per run (about 13 years), until the index's first day is reached


def nse_index_history(names):
    """{index name: prices dict} of daily index candles from NSE's index history, cached in state/nse_index.json.
    Each run adds the newest days; older years are filled in a slice per run until NSE has nothing older."""
    import urllib.parse
    import urllib.request
    path = os.path.join(STATE_DIR, "nse_index.json")
    try:
        with open(path) as f:
            cache = json.load(f)
    except (OSError, ValueError):
        cache = {}
    hdr = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
           "Accept": "application/json"}
    fails = [0]

    def window(name, a, b):
        url = NSE_HIST.format(name=urllib.parse.quote(name), a=a.strftime("%d-%m-%Y"), b=b.strftime("%d-%m-%Y"))
        for attempt in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=40) as r:
                    j = json.loads(r.read())
                time.sleep(0.4)
                out = {}
                for x in j.get("data") or []:
                    d = dt.datetime.strptime(x["EOD_TIMESTAMP"].title(), "%d-%b-%Y").date().isoformat()
                    c = float(x.get("EOD_CLOSE_INDEX_VAL") or 0)
                    if c > 0:
                        o, h, lo = (float(x.get(k) or c) for k in ("EOD_OPEN_INDEX_VAL", "EOD_HIGH_INDEX_VAL", "EOD_LOW_INDEX_VAL"))
                        tov = float(x.get("HIT_TURN_OVER") or 0) * 1e7   # rupees; volume = turnover / close, so Avg Vol reads in rupees
                        out[d] = [o or c, max(h, c), min(lo or c, c), c, tov / c]
                return out
            except Exception:
                time.sleep(2 + 3 * attempt)
        fails[0] += 1
        return None

    today = dt.date.today()
    for name in names:
        ent = cache.setdefault(name, {"bars": {}, "done": False})
        bars = ent["bars"]
        if fails[0] >= 6:
            break
        # newest days: from a week before the last cached day (or 60 days back) to today
        start = (dt.date.fromisoformat(max(bars)) - dt.timedelta(days=7)) if bars else today - dt.timedelta(days=NSE_WINDOW)
        b = today
        while b >= start:
            a = max(start, b - dt.timedelta(days=NSE_WINDOW - 1))
            got = window(name, a, b)
            if got is None:
                break
            bars.update(got)
            b = a - dt.timedelta(days=1)
        # older years, a slice per run
        empty, n = 0, 0
        b = dt.date.fromisoformat(min(bars)) - dt.timedelta(days=1) if bars else start - dt.timedelta(days=1)
        while not ent["done"] and n < NSE_BACKFILL:
            if b.year < 1990:
                ent["done"] = True
                break
            a = b - dt.timedelta(days=NSE_WINDOW - 1)
            got = window(name, a, b)
            n += 1
            if got is None:
                break
            if got:
                bars.update(got)
                empty = 0
            else:
                empty += 1
                if empty >= 4:   # about eight months with nothing: before the index began
                    ent["done"] = True
            b = a - dt.timedelta(days=1)
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(cache, f, separators=(",", ":"))
    os.replace(path + ".tmp", path)
    out = {}
    for name in names:
        bars = (cache.get(name) or {}).get("bars") or {}
        if len(bars) < 20:
            continue
        ds = sorted(bars)
        a = np.array([bars[d] for d in ds], float)
        out[name] = {"dates": ds, "open": a[:, 0], "high": a[:, 1], "low": a[:, 2], "close": a[:, 3], "volume": a[:, 4]}
        log(f"NSE index {name}: {len(ds)} days, {ds[0]} to {ds[-1]}{'' if cache[name].get('done') else ' (older years still loading)'}")
    if fails[0]:
        log(f"NSE index history: {fails[0]} requests failed")
    return out


def fetch_index_charts(market):
    """Daily candles of each index: India from NSE, else the ETF that tracks it, as far back as Twelve Data goes.
    Returns (rows for write_charts, prices, list for the page)."""
    rows, prices, listing = [], {}, []
    nse = {}
    if market == "in":
        try:
            nse = nse_index_history([v[1] for v in NSE_INDEX.values()])
        except Exception as e:  # fall back to the ETFs
            log(f"NSE index history skipped: {type(e).__name__}: {e}")
    for sym, mic, name in INDEX_CHARTS.get(market, []):
        real = NSE_INDEX.get(name) if market == "in" else None
        if real and real[1] in nse:
            prices[real[0]] = nse[real[1]]
            rows.append({"s": real[0], "n": name, "x": "Index"})
            listing.append({"s": real[0], "n": name})
            continue
        try:
            data = td_get("/time_series", {"symbol": sym, "mic_code": mic, "interval": "1day", "outputsize": 5000, "order": "asc"}) or {}
            v = [x for x in (data.get("values") or []) if float(x.get("close") or 0) > 0]
            if len(v) < 20:
                log(f"Index chart {name} ({sym}): no prices")
                continue
            c = np.array([float(x["close"]) for x in v])
            prices[sym] = {"dates": [x["datetime"][:10] for x in v], "close": c,
                           "open": np.array([float(x.get("open") or x["close"]) for x in v]),
                           "high": np.array([float(x.get("high") or x["close"]) for x in v]),
                           "low": np.array([float(x.get("low") or x["close"]) for x in v]),
                           "volume": np.array([float(x.get("volume") or 0) for x in v])}
            rows.append({"s": sym, "n": f"{name} ({sym} ETF)", "x": "ETF"})
            listing.append({"s": sym, "n": name, "etf": sym})
        except Exception as e:   # never stop the update for an index chart
            log(f"Index chart {name} ({sym}) skipped: {type(e).__name__}")
    log(f"Index charts: {', '.join(x['n'] + ('' if x.get('etf') else ' (index)') for x in listing) or 'none'}")
    return rows, prices, listing


BREADTH_PCT = 0.15   # within 15% of the all-time high (his ask, 10 Dec 2026)
BREADTH_SMA = 200    # second breadth line: % of stocks closing above their 200-day SMA (his ask, 16 Dec 2026)


def sma_above(c, n=BREADTH_SMA):
    """For each day: True / False = close above / not above its n-day simple moving average; None before n days of closes."""
    c = np.asarray(c, dtype=float)
    ok = np.isfinite(c)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, c, 0.0))])
    cn = np.concatenate([[0], np.cumsum(ok)])
    out = [None] * len(c)
    if len(c) < n:
        return out
    k = cn[n:] - cn[:-n]                                  # closes in the window ending on day n-1, n, ...
    sma = (cs[n:] - cs[:-n]) / np.maximum(k, 1)
    valid = ok[n - 1:] & (k >= int(n * 0.9))              # a few missing days are fine
    up = c[n - 1:] > sma
    for j in np.flatnonzero(valid).tolist():
        out[n - 1 + j] = bool(up[j])
    return out


def market_breadth(market, rows, prices, longd):
    """Market breadth line (his ask, 10 Dec 2026): on each day, how many of the market's rated stocks closed within 15%
    of their all-time high. All-time high = highest high since 2001: the cached monthly candles (2001 on) and daily
    candles (2012 on) before the daily prices, rescaled to them, then the daily prices; bad one-bar spikes cut back.
    Also: how many closed above their 200-day SMA ("a"), out of the stocks with 200 days of closes by then ("aof").
    Returns {"t": [days since 1970], "n": [count], "of": [stocks with a price that day], "a": [...], "aof": [...]} or None."""
    epoch = np.datetime64("1970-01-01", "D")
    cnt, tot = {}, {}
    acnt, atot = {}, {}
    used = 0
    for r in rows:
        p = prices.get(r["s"])
        if not p or len(p["dates"]) < 2:
            continue
        L = longd.get(r["s"]) or {}
        try:
            d = with_old_daily(p, L.get("d"))
            o, h, l, c = clip_wicks(d["open"], d["high"], d["low"], d["close"], "d", market)
            prior = 0.0
            M = L.get("m")
            if M and len(M["dates"]):   # monthly candles before the daily ones: only their highest high is needed
                mb, n_old = tf_series(p, L, "m")
                if n_old:
                    _, mh, _, _ = clip_wicks(mb["open"][:n_old + 2], mb["high"][:n_old + 2], mb["low"][:n_old + 2],
                                             mb["close"][:n_old + 2], "m")
                    first = str(d["dates"][0])[:7]
                    keep = [i for i in range(n_old) if str(mb["dates"][i])[:7] < first]
                    if keep:
                        prior = float(np.nanmax(mh[keep]))
            ath = np.maximum.accumulate(np.maximum(np.nan_to_num(h, nan=0.0), prior))
            near = c >= (1 - BREADTH_PCT) * ath
            above = sma_above(c)
            t = (np.array([str(x)[:10] for x in d["dates"]], dtype="datetime64[D]") - epoch).astype(np.int64)
        except Exception:
            continue
        used += 1
        for ti, ok in zip(t.tolist(), near.tolist()):
            tot[ti] = tot.get(ti, 0) + 1
            if ok:
                cnt[ti] = cnt.get(ti, 0) + 1
        for ti, ab in zip(t.tolist(), above):
            if ab is not None:
                atot[ti] = atot.get(ti, 0) + 1
                if ab:
                    acnt[ti] = acnt.get(ti, 0) + 1
    if not tot:
        return None
    big = max(tot.values())
    ts = [t for t in sorted(tot) if tot[t] >= 0.05 * big]   # drop holiday days where only a handful of stocks traded
    log(f"Market breadth {market}: {cnt.get(ts[-1], 0)} of {tot[ts[-1]]} stocks within {int(BREADTH_PCT * 100)}% of their"
        f" all-time high on the latest day; {len(ts)} days from {str(epoch + ts[0])}; {used} stocks")
    log(f"Market breadth {market}: {acnt.get(ts[-1], 0)} of {atot.get(ts[-1], 0)} stocks above their {BREADTH_SMA}-day SMA"
        f" on the latest day")
    return {"t": ts, "n": [cnt.get(t, 0) for t in ts], "of": [tot[t] for t in ts],
            "a": [acnt.get(t, 0) for t in ts], "aof": [atot.get(t, 0) for t in ts]}


def chart_file_name(sym):
    """Safe file name for a ticker (M&M -> M~26M). The page uses the same rule."""
    return "".join(c if (c.isascii() and (c.isalnum() or c in "_-")) else "~%02x" % ord(c) for c in sym) + ".json"


def _two_clusters(corr):
    """Average-linkage clustering down to two groups. Returns (a, b) index lists."""
    clusters = [[i] for i in range(len(corr))]
    while len(clusters) > 2:
        best, pair = -9, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                v = corr[np.ix_(clusters[i], clusters[j])].mean()
                if v > best:
                    best, pair = v, (i, j)
        i, j = pair
        clusters[i] += clusters.pop(j)
    return clusters


def audit_groups(market, rows, prices, themes):
    """Report groups whose stocks trade as two separate packs, and naming problems. Symbols only in the log."""
    latest = max(prices[r["s"]]["dates"][-1] for r in rows)
    rets = {}
    for r in rows:
        p = prices[r["s"]]
        c = np.asarray(p["close"][-61:], float)
        if len(c) == 61 and p["dates"][-1] == latest and (c > 0).all():
            rets[r["s"]] = np.diff(np.log(c))
    groups = {}
    for r in rows:
        for ti, lv in r.get("th", []):
            groups.setdefault(("theme", themes[ti]["name"]), []).append(r)
        if r.get("ind"):
            groups.setdefault(("industry", r["ind"]), []).append(r)
    flagged = 0
    for (kind, name), members in sorted(groups.items()):
        m = [r for r in members if r["s"] in rets]
        if len(m) < 6:
            continue
        x = np.array([rets[r["s"]] for r in m])
        x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
        corr = (x @ x.T) / x.shape[1]
        a, b = _two_clusters(corr)
        if min(len(a), len(b)) < 2:
            continue
        within = (corr[np.ix_(a, a)][~np.eye(len(a), dtype=bool)].mean() + corr[np.ix_(b, b)][~np.eye(len(b), dtype=bool)].mean()) / 2
        cross = corr[np.ix_(a, b)].mean()
        rs = lambda idx: np.nanmean([m[i]["r3"] if m[i]["r3"] is not None else np.nan for i in idx])
        if cross < 0.2 and within - cross > 0.2 and abs(rs(a) - rs(b)) >= 15:
            flagged += 1
            hi, lo = (a, b) if rs(a) > rs(b) else (b, a)
            sym = lambda idx: " ".join(m[i]["s"] for i in sorted(idx, key=lambda i: -m[i]["v"]))
            print(f"MIXED|{kind}|{name}|stronger: {sym(hi)}|weaker: {sym(lo)}", flush=True)
    log(f"Group check: {flagged} groups trade as two separate packs (MIXED lines)")
    names = {}
    for r in rows:
        k = re.sub(r"[^A-Z0-9]", "", (r["n"] or "").upper().replace("LIMITED", "LTD"))
        names.setdefault(k, []).append(r["s"])
    same = [v for v in names.values() if len(v) > 1]
    for v in same:
        print(f"SAMENAME|{' '.join(v)}", flush=True)
    log(f"Name check: {len(same)} company names used by more than one symbol (SAMENAME lines)")


WICK = {"d": (1.15, 1.15), "w": (1.25, 1.2), "m": (1.35, 1.25),   # (vs the bar's body, vs both neighbours' extremes)
        "d_us": (1.6, 1.5)}   # US daily: no price limits, real one-day spikes happen; only cut the absurd ones
CLIPPED = [0]


def clip_wicks(o, h, l, c, tf, market=None):
    """Bad ticks in the data show as one-bar spikes (his BIOCON July 2005 monthly, 6 Dec 2026: Zerodha has that month
    at 34.85-38.65). A high far above both the bar's body and both neighbours' highs is cut back to the higher of
    the body and the lower neighbour high; lows the same way. Only for the chart files."""
    o, h, l, c = (np.asarray(x, float).copy() for x in (o, h, l, c))
    if len(c) < 3:
        return o, h, l, c
    kb, kn = WICK["d_us"] if tf == "d" and market == "us" else WICK[tf]
    bh, bl = np.maximum(o, c), np.minimum(o, c)
    ph, nh = np.r_[h[1], h[:-1]], np.r_[h[1:], h[-2]]
    pl, nl = np.r_[l[1], l[:-1]], np.r_[l[1:], l[-2]]
    with np.errstate(invalid="ignore", divide="ignore"):
        up = (h > bh * kb) & (h > np.maximum(ph, nh) * kn)
        dn = (l < bl / kb) & (l < np.minimum(pl, nl) / kn) & (l > 0)
    h[up] = np.maximum(bh[up], np.minimum(ph[up], nh[up]))
    l[dn] = np.minimum(bl[dn], np.maximum(pl[dn], nl[dn]))
    h, l = np.maximum(h, bh), np.minimum(l, bl)
    CLIPPED[0] += int(up.sum() + dn.sum())
    return o, h, l, c


def load_written_desc(market):
    """{symbol: one plain line on what the company does}, written by Claude from his own knowledge (his ask, 9 Dec 2026:
    Twelve Data's first sentence often says nothing about the business). Sealed like the theme files."""
    path = os.path.join(ROOT, "data", f"desc_{market}.sealed.json")
    if not os.path.exists(path):
        return {}
    try:
        return unseal(path, ensure_theme_key()) or {}
    except Exception as e:  # never stop the update for this
        log(f"Company lines couldn't be opened ({type(e).__name__})")
        return {}


def write_charts(market, rows, prices, password, encrypted=True, longd=None, descs=None, themes=None, wdesc=None, peer_map=None):
    """One file per stock with its daily candles since PRICE_START (the page cuts them at an "as of" date), and
    the weekly / monthly candles from before them ("pw" / "pm", rescaled) for the weekly and monthly charts."""
    import shutil
    final_dir = os.path.join(STATE_DIR, f"charts_{market}")
    tmp_dir = final_dir + "_new"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir)
    epoch = dt.date(1970, 1, 1)
    salt = os.urandom(16)
    key = derive_key(password, salt) if encrypted else None
    with open(os.path.join(tmp_dir, "key.json"), "w") as f:
        json.dump({"v": 1, "iter": ITERATIONS, "salt": b64(salt), "encrypted": encrypted}, f)
    for r in rows:
        p = dict(with_old_daily(prices[r["s"]], ((longd or {}).get(r["s"]) or {}).get("d")))
        p["open"], p["high"], p["low"], p["close"] = clip_wicks(p["open"], p["high"], p["low"], p["close"], "d", market)
        sl = slice(None)
        payload = {
            "t": [(dt.date.fromisoformat(d) - epoch).days for d in p["dates"][sl]],
            "o": [round(float(x), 2) for x in p["open"][sl]],
            "h": [round(float(x), 2) for x in p["high"][sl]],
            "l": [round(float(x), 2) for x in p["low"][sl]],
            "c": [round(float(x), 2) for x in p["close"][sl]],
            "v": [int(x) for x in p["volume"][sl]],
        }
        if (wdesc or {}).get(r["s"]):
            payload["dw"] = wdesc[r["s"]]   # Claude's plain line on the business (his ask, 9 Dec 2026), shown as written
        if (descs or {}).get(r["s"]):
            payload["d"] = descs[r["s"]]   # what the company does, one line
        # labels travel with the chart, so a chart opened for a stock outside today's list still names its themes
        # (his ask, 9 Dec 2026); themes by id, since the page's theme list order can change between runs
        th = [[themes[ti]["id"], lv] for ti, lv in r.get("th", []) if themes and ti < len(themes)]
        if th:
            payload["th"] = th
        if r.get("sec"):
            payload["sec"], payload["ind"] = r["sec"], r.get("ind") or ""
        if (peer_map or {}).get(r["s"]):
            payload["pe"] = peer_map[r["s"]]   # closest peers, closest first: [symbol, tier]
        for tf in ("w", "m"):
            bars, n_old = tf_series(p, (longd or {}).get(r["s"]), tf)
            if n_old:
                bars = dict(bars)
                bars["open"], bars["high"], bars["low"], bars["close"] = clip_wicks(bars["open"], bars["high"], bars["low"], bars["close"], tf)
                payload["p" + tf] = {"t": [(dt.date.fromisoformat(d) - epoch).days for d in bars["dates"][:n_old]],
                                     **{k[0]: [round(float(x), 2) for x in bars[k][:n_old]] for k in ("open", "high", "low", "close")},
                                     "v": [int(x) for x in bars["volume"][:n_old]]}
        body = json.dumps(payload, separators=(",", ":")).encode()
        if encrypted:
            iv, ct = seal(key, body)
            out = {"iv": b64(iv), "data": b64(ct)}
        else:
            out = payload
        with open(os.path.join(tmp_dir, chart_file_name(r["s"])), "w") as f:
            json.dump(out, f, separators=(",", ":"))
    shutil.rmtree(final_dir, ignore_errors=True)
    os.rename(tmp_dir, final_dir)
    log(f"Wrote {len(rows)} chart files to {final_dir}; {CLIPPED[0]} one-bar spikes in highs / lows cut back")


LIVE_BARS = 600   # enough daily candles for RS 12M, SMA 200 rising for 250 candles and the 100-week Big Gainers Weekly


def save_live_base(market, stocks, prices, rows, latest, cfg):
    """The rated stocks' last LIVE_BARS daily candles (split-fixed) and their names, kept in the private cache for
    pipeline/live.py, which adds today's unfinished candle from Twelve Data quotes every 15 minutes."""
    import pickle
    base = {"asOf": latest, "made": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "stocks": {}, "prices": {}}
    for r in rows:
        sym = r["s"]
        p, st = prices.get(sym), stocks.get(sym)
        if not p or not st:
            continue
        base["stocks"][sym] = {"name": st["name"], "mic": st["mic"], "x": st.get("x") or cfg["mics"].get(st["mic"], "")}
        base["prices"][sym] = {k: (list(v[-LIVE_BARS:]) if k == "dates" else np.asarray(v[-LIVE_BARS:], np.float32))
                               for k, v in p.items() if k in ("dates", "open", "high", "low", "close", "volume")}
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(os.path.join(STATE_DIR, f"live_base_{market}.pkl"), "wb") as f:
        pickle.dump(base, f, protocol=pickle.HIGHEST_PROTOCOL)
    log(f"Live base: {len(base['stocks'])} stocks as of {latest}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=list(MARKETS), required=True)
    ap.add_argument("--no-encrypt", action="store_true", help="write plain JSON (local testing only)")
    ap.add_argument("--profile-minutes", type=float, default=PROFILE_MINUTES)
    ap.add_argument("--descriptions", type=float, default=0, help="minutes to spend fetching company descriptions")
    args = ap.parse_args()

    if not API_KEY:
        raise SystemExit("TWELVEDATA_API_KEY is not set")
    password = os.environ.get("SITE_PASSWORD", "")
    if not args.no_encrypt and not password:
        raise SystemExit("SITE_PASSWORD is not set")

    cfg = {**MARKETS[args.market], "_market": args.market}
    t0 = time.monotonic()
    log(f"Market Pulse build: {cfg['label']} (pacing {CREDITS_PER_MIN:.0f} credits/min)")

    stocks = fetch_universe(cfg)
    if cfg.get("boards"):
        taiwan_boards(stocks)
    if cfg.get("fx"):   # traded value in US$: divide local value by 1e6 x (local per US$)
        fx = td_get("/exchange_rate", {"symbol": f"USD/{cfg['fx']}"})
        try:
            rate = float(fx["rate"])
        except (TypeError, KeyError, ValueError):
            raise SystemExit(f"Could not get the USD/{cfg['fx']} rate; stopping without changing the page.")
        cfg["value_divisor"] = 1e6 * rate
        log(f"Traded value in US$ at USD/{cfg['fx']} {rate:.2f}")
    prices = fetch_prices_weekly(args.market, cfg, stocks)
    end = os.environ.get("END_DATE", "").strip()
    if end:   # ignore bars after this date (e.g. a run during market hours: today's bar is incomplete)
        for sym in list(prices):
            p = prices[sym]
            n = int(np.searchsorted(np.array(p["dates"]), end, side="right"))
            if n == 0:
                del prices[sym]; continue
            for key in ("open", "high", "low", "close", "volume"):
                p[key] = p[key][:n]
            p["dates"] = p["dates"][:n]
        log(f"Using bars up to {end} only")
    if not prices:
        raise SystemExit("No price data downloaded; stopping without changing the page.")
    try:
        drop_holiday_bars(args.market, prices)
    except Exception as e:  # never stop the update for this
        log(f"Holiday filler check skipped: {type(e).__name__}: {e}")
    prices = {k: v for k, v in prices.items() if len(v["dates"]) >= 20}
    try:
        fix_splits(args.market, prices)
    except Exception as e:  # never stop the update for this
        log(f"Split fix skipped: {type(e).__name__}: {e}")
    for sym, nm in NAME_FIX.get(args.market, {}).items():
        if sym in stocks:
            stocks[sym]["name"] = nm
    old = OLD_SYMBOLS.get(args.market, {})
    gone = {}
    for sym in [x for x in prices if x in old]:
        prices.pop(sym)
        gone[sym] = old[sym]
    prefer = {m[0].replace(" ", ".") for t in load_theme_defs(args.market) for m in t["members"] if m[3] >= 1}
    labelled = {k for k, v in load_profiles(args.market).items() if (v or {}).get("sec")}
    try:   # one row per stock: old tickers out, the symbol the exchange lists today kept
        import dupes
        listed = dupes.exchange_list(args.market, STATE_DIR, log)
        # when the list can't settle it: has a Twelve Data profile, used in the theme map, busier, shorter
        rank = lambda x: (x not in labelled, x not in prefer, -float(np.mean(prices[x]["volume"][-50:])), len(x), x)
        found = dupes.drop(prices, stocks, name_key, listed, rank, log)
        gone.update(found)
        RENAMED.update(dupes.remember(args.market, STATE_DIR, gone, prices))
        prof = load_profiles(args.market)   # the kept symbol takes over the sector and industry if it has none yet
        moved = [(a, b) for a, b in found.items() if (prof.get(a) or {}).get("sec") and not (prof.get(b) or {}).get("sec")]
        for a, b in moved:
            prof[b] = prof[a]
        if moved:
            save_profiles(args.market, prof)
        log(f"Duplicates {args.market}: {len(found)} symbols dropped; exchange list has {len(listed)}; {len(RENAMED)} old symbols remembered")
    except Exception as e:  # never stop the update for this
        log(f"Duplicate check skipped: {type(e).__name__}: {e}")
    rows, latest = compute(stocks, prices, cfg)
    days, hsyms, snaps = compute_history(prices, cfg)
    if os.environ.get("STUDY_RUN") == "1" and args.market == "in":   # RS check for UCOBANK (his question, 6 Dec 2026), sealed
        try:
            import study
            dbg = {}
            for day in ("2022-12-06", "2022-11-22"):
                if day not in days:
                    continue
                t = days.index(day)
                out = {"n": int(snaps[t]["n"])}
                for sym in ("UCOBANK", "PNB", "BANKBARODA", "MAHABANK", "IOB", "CENTRALBK"):
                    if sym not in hsyms:
                        out[sym] = "not in list"; continue
                    j = hsyms.index(sym); p = prices[sym]
                    d = list(p["dates"]); k = max(i for i, x in enumerate(d) if x <= day)
                    c = [float(x) for x in p["close"]]
                    out[sym] = {"bar": d[k], "bars": k, "c": c[k], "c63": c[k - 63] if k >= 63 else None, "d63": d[k - 63] if k >= 63 else None,
                                "c126": c[k - 126] if k >= 126 else None, "d126": d[k - 126] if k >= 126 else None,
                                "rs3": int(HIST_RS["r3"][t, j]), "rs6": int(HIST_RS["r6"][t, j]),
                                "dates_near": d[max(0, k - 70):k + 1][::7]}
                r3 = []
                for sym, p in prices.items():
                    d = p["dates"]; k = int(np.searchsorted(np.array(d), day, side="right")) - 1
                    if k >= 63 and p["close"][k - 63] > 0:
                        r3.append((float(p["close"][k]) / float(p["close"][k - 63]) - 1, sym))
                r3.sort(reverse=True)
                out["top_r3"] = [[round(x, 2), s_] for x, s_ in r3[:60]]
                out["pct"] = {q: round(float(np.percentile([x for x, _ in r3], q)), 3) for q in (50, 75, 90, 95, 99)}
                dbg[day] = out
            json.dump(study.seal_for(os.path.join(ROOT, "pipeline", "study_pub.pem"), dbg), open(os.path.join(STATE_DIR, "study_dbg_in.sealed.json"), "w"))
        except Exception as e:
            log(f"RS check failed: {type(e).__name__}")
    split_check(args.market, prices)
    try:   # fresh-uptrend watchlist (pipeline/fresh.py): counts and symbols in the log only, no page change yet
        import fresh
        fresh.report(args.market, prices, rows, days, hsyms, snaps, log)
    except Exception as e:  # never stop the update for this
        log(f"Fresh list report skipped: {type(e).__name__}")
    astats = None   # the A+ setup and Review Setups were removed (his call, 5 Dec 2026)
    try:   # Scans tab: Breakout (pipeline/scans.py), today and every history day
        import scans
        res = scans.apply(prices, rows, days, hsyms, snaps, latest)
        for f, name in (("bo", "Big Gainers"), ("bd", "Big Losers"), ("bgw", "Big Gainers Weekly (week so far)")):
            log(f"{name} scan {args.market} on {latest}: {res[f][0]} stocks; {res[f][1]} of {len(days)} history days have at least one")
    except Exception as e:  # never stop the update for this
        log(f"Scans skipped: {type(e).__name__}")
    try:
        longd = fetch_long(args.market, [r["s"] for r in rows], stocks)
    except Exception as e:  # never stop the update for this
        longd = {}
        log(f"Long history skipped: {type(e).__name__}")
    bo_out = None
    try:   # Base Watch scans, daily and weekly (pipeline/bases.py; his ask, 7 Dec 2026), today and every history day
        import bases
        _, bo_out = bases.apply(prices, rows, days, hsyms, snaps, latest, longd, (with_old_daily, tf_series, clip_wicks), args.market, log,
                                min_raw_value=cfg["min_value"] * cfg["value_divisor"], value_divisor=cfg["value_divisor"])
        if bo_out:   # names and exchanges for the list and the TradingView / MarketInOut copy
            for x in bo_out["list"]:
                st = stocks.get(x["s"]) or {}
                x["n"] = st.get("name") or x["s"]
                x["x"] = st.get("x") or cfg["mics"].get(st.get("mic"), "")
    except Exception as e:  # never stop the update for this
        log(f"Base Watch skipped: {type(e).__name__}: {e}")
    if SCAN_FLAGS:
        try:   # Big movers filter (his advance criteria, base / no base, base length) + volume shift: latest day
            feats = (astats or {}).get("feats") or {}
            d_last = np.datetime64(latest)
            n_ok = n_base = 0
            n_tf = {"w": [0, 0], "m": [0, 0]}
            n_vg, n_vgs = [0, 0, 0], [0, 0, 0]
            for r in rows:
                fd = feats.get(r["s"])
                if fd:
                    f, d64 = fd
                else:
                    pr = prices.get(r["s"])
                    if not pr or len(pr["close"]) < aplus.MIN_BARS + 5:
                        continue
                    f = aplus.arrays(pr["open"], pr["high"], pr["low"], pr["close"], pr["volume"])
                    d64 = np.array(pr["dates"], dtype="datetime64[D]")
                b = int(np.searchsorted(d64, d_last, side="right")) - 1
                if b < 0:
                    continue
                vs = aplus.vol_shift(f["v"], f["h"], b + 1)        # volume transition up to and including today
                if vs and vs["grade"]:
                    r["vg"] = int(vs["grade"])                     # 2 Exceptional, 1 Clear
                    r["vm"] = round(vs["move"], 1) if vs["move"] < 1000 else 999
                    n_vg[vs["grade"]] += 1
                st = aplus.strength(f, b)
                if st["ok"]:
                    r["sg"] = 1
                    n_ok += 1
                    if vs and vs["grade"]:
                        n_vgs[vs["grade"]] += 1
                    if st["base"] is not None:
                        r["sb"] = int(st["base"])
                        n_base += 1
                pr = prices.get(r["s"])
                if not pr:
                    continue
                pcut = {k: (v[:int(np.searchsorted(np.array(pr["dates"], dtype="datetime64[D]"), d_last, side="right"))]) for k, v in pr.items()}
                for tf in ("w", "m"):
                    bars, _ = tf_series(pcut, longd.get(r["s"]), tf)
                    if len(bars["dates"]) < 10:
                        continue
                    ft = aplus.arrays(bars["open"], bars["high"], bars["low"], bars["close"], bars["volume"])
                    st = aplus.strength(ft, len(bars["dates"]) - 1, tf)
                    if st["ok"]:
                        r["sg" + tf] = 1
                        n_tf[tf][0] += 1
                        if st["base"] is not None:
                            r["sb" + tf] = int(st["base"])
                            n_tf[tf][1] += 1
            log(f"Big movers {args.market}: daily {n_ok} of {len(rows)} ({n_base} in a base) | weekly {n_tf['w'][0]} ({n_tf['w'][1]} in a base)"
                f" | monthly {n_tf['m'][0]} ({n_tf['m'][1]} in a base)")
            log(f"Volume shift {args.market}: exceptional {n_vg[2]}, clear {n_vg[1]} of {len(rows)} shown | "
                f"among daily big movers: exceptional {n_vgs[2]}, clear {n_vgs[1]} of {n_ok}")
        except Exception as e:  # never stop the update for this
            log(f"Big-movers filter skipped: {e}")
    if SCAN_FLAGS:
        try:
            if snaps:
                hist_flags(prices, days, hsyms, snaps, (astats or {}).get("feats"), longd)
        except Exception as e:  # never stop the update for this
            log(f"History flags skipped: {type(e).__name__}: {e}")
    try:
        stock_check(args.market, stocks, prices, days, hsyms, snaps, cfg)
    except Exception as e:  # checks must never stop the update
        log(f"Stock check skipped: {e}")
    # every stock shown on some day since HIST_START gets names, labels, themes and a chart
    peak_v = np.zeros(len(hsyms))
    for x in snaps:
        np.maximum.at(peak_v, x["i"], x["v"])
    today_set = {r["s"] for r in rows}
    past = sorted(hsyms[j] for j in np.flatnonzero(peak_v > 0) if hsyms[j] not in today_set)
    peak = {hsyms[j]: float(peak_v[j]) for j in np.flatnonzero(peak_v > 0)}
    extra = [{"s": s, "n": stocks[s]["name"], "x": stocks[s].get("x") or cfg["mics"][stocks[s]["mic"]], "v": 0} for s in past]
    if days and days[-1] == latest:   # check line: the latest day must match today's numbers
        x = snaps[-1]
        last = {hsyms[j]: tuple(int(q) for q in t) for j, *t in zip(x["i"], x["w"], x["m"], x["q"], x["a"], x["b"], x["j"], x["c"])}
        cur = lambda r: tuple(r[k] or 0 for k in ("r5", "r21", "r42", "r3", "r6", "r9", "r12"))
        diffs = [max(abs(a - b) for a, b in zip(last[r["s"]], cur(r))) for r in rows if r["s"] in last and last[r["s"]] != cur(r)]
        log(f"Check history vs today: {len(last)} shown on {latest} in history, {len(rows)} today, "
            f"{len(diffs)} differ (largest gap {max(diffs) if diffs else 0}); rated {x['n']} in history vs {RATED[0]} today; "
            f"{sum(1 for r in rows if r['s'] not in last)} shown today but not in history")
    if args.market == "in":   # check line: old NSE symbols that should no longer show
        old = {"MOTHERSUMI", "ADANITRANS", "IBULHSGFIN", "MCDOWELL.N", "PVR", "TATAMOTORS", "L&TFH", "AMARAJABAT", "GMRINFRA"}
        log(f"Check old symbols still shown: {' '.join(sorted(r['s'] for r in rows if r['s'] in old)) or 'none'}")

    profiles = load_profiles(args.market)
    t_prof = time.monotonic()
    profiles = update_profiles(args.market, rows, stocks, profiles, args.profile_minutes)
    left = args.profile_minutes - (time.monotonic() - t_prof) / 60
    if extra and left > 1:   # then stocks that only qualified in the past, busiest first
        profiles = update_profiles(args.market, [{"s": e["s"], "v": peak[e["s"]]} for e in extra], stocks, profiles, left)
    profiles = update_descriptions(args.market, rows, stocks, profiles, args.descriptions)
    for r in rows + extra:
        p = profiles.get(r["s"]) or {}
        r["sec"] = p.get("sec") or None
        r["ind"] = p.get("ind") or None

    # Theme Study tab (his ask, 6 Dec 2026): themes from his Google Sheet, measured on our prices
    study_rows, ix, text, find_rows = None, None, None, None
    try:
        import study
        study.RENAMED = RENAMED
        url, cache = os.environ.get("STUDY_SHEET_CSV", "").strip(), os.path.join(STATE_DIR, "study_sheet.csv")
        text = None
        if url:
            try:
                rq = requests.get(url, timeout=30)
                if rq.ok and "," in rq.text[:2000]:
                    text = rq.text
                    open(cache, "w").write(text)
                else:
                    log(f"Theme Study: the sheet link answered {rq.status_code}; using the last copy")
            except Exception as e:
                log(f"Theme Study: couldn't read the sheet ({type(e).__name__}); using the last copy")
        sealed = os.path.join(ROOT, "data", "study_sheet.sealed.json")   # a sealed copy, used until the link is set up
        if text is None and os.path.exists(sealed):
            try:
                text = unseal(sealed, ensure_theme_key())["csv"]
            except Exception as e:
                log(f"Theme Study: couldn't open the sealed copy ({type(e).__name__})")
        if text is None and os.path.exists(cache):
            text = open(cache).read()
        if text or os.environ.get("STUDY_RUN") == "1":
            got = fetch_prices({sym: {"symbol": sym, "mic": mic} for sym, mic, _ in study.INDEX[args.market]})
            ix = {nm: got[sym] for sym, mic, nm in study.INDEX[args.market] if sym in got}
            if args.market == "in":
                ix = {"Nifty 500": nifty500(got.get("MONIFTY500")), **{k: v for k, v in ix.items() if k != "Nifty 500"}}
                ix = {k: v for k, v in ix.items() if v}
        if text:
            study_rows, need = study.sheet_themes(args.market, text, prices, ix or {}, {k: v["name"] for k, v in stocks.items()}, log)
            if os.environ.get("STUDY_RUN") == "1" and args.market == "in" and ix.get("Nifty 500"):   # dates re-anchored on the Nifty 500
                json.dump(study.seal_for(os.path.join(ROOT, "pipeline", "study_pub.pem"),
                                         study.anchor(args.market, text, prices, ix["Nifty 500"], log)),
                          open(os.path.join(STATE_DIR, "study_anchor_in.sealed.json"), "w"))
            if os.environ.get("STUDY_RUN") == "1":   # the measured rows, sealed for the study author (fills the sheet's numbers)
                json.dump(study.seal_for(os.path.join(ROOT, "pipeline", "study_pub.pem"), study_rows),
                          open(os.path.join(STATE_DIR, f"study_rows_{args.market}.sealed.json"), "w"))
            have = {r["s"] for r in rows + extra}
            extra += [{"s": s, "n": stocks[s]["name"], "x": stocks[s].get("x") or cfg["mics"][stocks[s]["mic"]], "v": 0}
                      for s in sorted(need - have) if s in stocks and s in prices]
        # Theme Study finder (his ask, 15 Dec 2026): multi-month group runs found in the data, one year at a time,
        # kept in data/study_find.sealed.json ({market: [{name, start, end, stocks, drove, year}]}), measured like his sheet
        fpath = os.path.join(ROOT, "data", "study_find.sealed.json")
        if os.path.exists(fpath):
            fd = (unseal(fpath, ensure_theme_key()) or {}).get(args.market) or []
            if fd:
                if ix is None:
                    got = fetch_prices({sym: {"symbol": sym, "mic": mic} for sym, mic, _ in study.INDEX[args.market]})
                    ix = {nm: got[sym] for sym, mic, nm in study.INDEX[args.market] if sym in got}
                    if args.market == "in":
                        ix = {"Nifty 500": nifty500(got.get("MONIFTY500")), **{k: v for k, v in ix.items() if k != "Nifty 500"}}
                        ix = {k: v for k, v in ix.items() if v}
                find_rows, need = study.finder_themes(args.market, fd, prices, ix or {}, {k: v["name"] for k, v in stocks.items()}, log)
                if os.environ.get("STUDY_RUN") == "1":   # the finder's measured runs, sealed for the study author
                    json.dump(study.seal_for(os.path.join(ROOT, "pipeline", "study_pub.pem"), find_rows),
                              open(os.path.join(STATE_DIR, f"study_find_{args.market}.sealed.json"), "w"))
                have = {r["s"] for r in rows + extra}
                extra += [{"s": s, "n": stocks[s]["name"], "x": stocks[s].get("x") or cfg["mics"][stocks[s]["mic"]], "v": 0}
                          for s in sorted(need - have) if s in stocks and s in prices]
    except Exception as e:  # never stop the update for this
        import traceback
        log(f"Theme Study skipped: {type(e).__name__} at line {traceback.extract_tb(e.__traceback__)[-1].lineno}")
    themes = match_themes(args.market, rows + extra, stocks)
    if os.environ.get("STUDY_RUN") == "1":   # theme study (pipeline/study.py): results sealed for the author, counts in the log
        try:
            import study
            log(f"Theme study index proxies found: {', '.join(ix or {}) or 'none'}")
            study.discover(args.market, prices, ix or {}, stocks, profiles, rows + extra, themes, cfg["value_divisor"], cfg["min_price"],
                           os.path.join(STATE_DIR, f"study_{args.market}.sealed.json"), log)
        except Exception as e:  # never stop the update for this
            import traceback
            log(f"Theme study skipped: {type(e).__name__} at line {traceback.extract_tb(e.__traceback__)[-1].lineno}")
    if os.environ.get("IGNITION_RUN") == "1":   # theme ignition research (pipeline/ignition.py; his ask, 7 Dec 2026): log only
        try:
            import ignition
            ignition.run(args.market, prices, rows + extra, themes, cfg["value_divisor"], cfg["min_value"], cfg["min_price"], log,
                         longd=longd, with_old_daily=with_old_daily)
        except Exception as e:  # never stop the update for this
            import traceback
            log(f"Ignition research skipped: {type(e).__name__} at line {traceback.extract_tb(e.__traceback__)[-1].lineno}: {e}")
    ign_out = None
    try:   # Theme Ignitions tab (pipeline/ignition.py; his ask, 8 Dec 2026): strong events, his examples, the last 120 days
        import ignition
        fx_path = os.path.join(ROOT, "data", f"ign_fix_{args.market}.sealed.json")
        fixes = (unseal(fx_path, ensure_theme_key()) or []) if os.path.exists(fx_path) else []   # his review corrections
        ign_out = ignition.for_app(args.market, prices, rows + extra, themes, cfg["value_divisor"], cfg["min_value"], cfg["min_price"], log,
                                   longd=longd, with_old_daily=with_old_daily, fixes=fixes)
        names = {}
        for s_ in sorted(ign_out.pop("syms")):   # names and exchanges for the chart and the copy
            st = stocks.get(s_) or {}
            names[s_] = [st.get("name") or s_, st.get("x") or cfg["mics"].get(st.get("mic"), "")]
        ign_out["names"] = names
    except Exception as e:  # never stop the update for this
        import traceback
        ign_out = None
        log(f"Ignitions tab skipped: {type(e).__name__} at line {traceback.extract_tb(e.__traceback__)[-1].lineno}: {e}")
    if os.environ.get("EMERGING_TEST") == "1":   # emerging-themes back-test (pipeline/emerging.py): log only
        try:
            import emerging
            emerging.backtest(args.market, prices, days, cfg["value_divisor"], cfg["min_price"], profiles, rows + extra, themes, log)
        except Exception as e:  # never stop the update for this
            import traceback
            log(f"Emerging test skipped: {type(e).__name__} at line {traceback.extract_tb(e.__traceback__)[-1].lineno}")
    phases_out = None
    try:   # Theme phases (his ask, 6 Dec 2026): Emerging / Early / Established, measured against the benchmark
        import phases
        phases_out = phases.live(args.market, prices, rows, themes, profiles, ix, cfg["value_divisor"], cfg["min_price"], log)
        if os.environ.get("STUDY_RUN") == "1":   # back-test on the past themes and false-alarm count, sealed for the author
            import study
            pub = os.path.join(ROOT, "pipeline", "study_pub.pem")
            if text:
                json.dump(study.seal_for(pub, phases.backtest(args.market, prices, text, ix, cfg["value_divisor"], cfg["min_price"], log)),
                          open(os.path.join(STATE_DIR, f"study_phbt_{args.market}.sealed.json"), "w"))
            json.dump(study.seal_for(pub, phases.false_alarms(args.market, prices, rows, themes, profiles, ix, cfg["value_divisor"], cfg["min_price"], log)),
                      open(os.path.join(STATE_DIR, f"study_phfa_{args.market}.sealed.json"), "w"))
            json.dump(study.seal_for(pub, phases_out), open(os.path.join(STATE_DIR, f"study_phlive_{args.market}.sealed.json"), "w"))
    except Exception as e:  # never stop the update for this
        import traceback
        log(f"Theme phases skipped: {type(e).__name__} at line {traceback.extract_tb(e.__traceback__)[-1].lineno}")
    peer_map = {}
    try:   # closest peers for the chart's Peers panel (pipeline/peers.py; his ask, 9 Dec 2026)
        import peers
        cur = peers.load_curated(os.path.join(ROOT, "data", f"peers_{args.market}.sealed.json"),
                                 os.path.join(ROOT, "data", f"peers_{args.market}.json"), unseal, ensure_theme_key, log)
        back = int(os.environ.get("PEERS_DAYS") or 0)   # 0 = today's Big Gainers only
        peer_map = peers.build(args.market, rows, prices, themes, cur, log, review=peers.review_set(rows, snaps, hsyms, back))
    except Exception as e:  # never stop the update for this
        import traceback
        log(f"Peers skipped: {type(e).__name__} at line {traceback.extract_tb(e.__traceback__)[-1].lineno}: {e}")
    try:
        audit_groups(args.market, rows, prices, themes)
    except Exception as e:  # checks must never stop the update
        log(f"Group check skipped: {e}")

    payload = {
        "market": args.market,
        "label": cfg["label"],
        "currency": cfg["currency"],
        "valueUnit": cfg["value_unit"],
        "groupMin": cfg["group_min_value"],
        "asOf": latest,
        "hist": {"from": days[0], "to": days[-1]} if days else None,
        "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "stocks": rows,
        "themes": themes,
        "renamed": RENAMED,   # old symbol -> current one, for his watchlists and setups
    }
    if study_rows is not None:
        payload["study"] = study_rows
    if find_rows is not None:
        payload["study_find"] = find_rows   # Theme Study finder candidates (his review: approve / not approved)
    if phases_out:
        payload["phases"] = phases_out
    if bo_out:
        payload["breakouts"] = bo_out   # Past breakouts tab (pipeline/bases.py)
    if ign_out:
        payload["ignitions"] = ign_out   # Theme Ignitions tab (pipeline/ignition.py)
    try:   # market breadth line under the index charts
        br = market_breadth(args.market, rows, prices, longd)
        if br:
            payload["breadth"] = br
    except Exception as e:  # never stop the update for this
        log(f"Market breadth skipped: {type(e).__name__}: {e}")
    ix_rows, ix_prices, ix_list = [], {}, []
    try:
        ix_rows, ix_prices, ix_list = fetch_index_charts(args.market)
    except Exception as e:  # never stop the update for this
        log(f"Index charts skipped: {type(e).__name__}")
    if ix_list:
        payload["indices"] = ix_list   # index charts: searchable on the page, opened like a stock chart
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode()

    os.makedirs(STATE_DIR, exist_ok=True)
    if args.no_encrypt:
        out_path = os.path.join(STATE_DIR, f"{args.market}.json")
        with open(out_path, "wb") as f:
            f.write(body)
    else:
        out_path = os.path.join(STATE_DIR, f"{args.market}.enc.json")
        with open(out_path, "w") as f:
            json.dump(encrypt(body, password), f)

    try:   # starting point for the live refresh in market hours (pipeline/live.py; his ask, 14 Dec 2026)
        save_live_base(args.market, stocks, prices, rows, latest, cfg)
    except Exception as e:  # never stop the update for this
        log(f"Live base skipped: {type(e).__name__}: {e}")

    info = {r["s"]: {k: r.get(k) for k in ("s", "n", "x", "sec", "ind", "th")} for r in rows + extra}
    if days:
        write_history(args.market, days, hsyms, snaps, info, password, encrypted=not args.no_encrypt)
    wdesc = load_written_desc(args.market)
    log(f"Company lines: {sum(1 for r in rows + extra if r['s'] in wdesc)} of {len(rows + extra)} stocks have a written line")
    write_charts(args.market, rows + extra + [r for r in ix_rows if r["s"] not in prices], {**ix_prices, **prices}, password, encrypted=not args.no_encrypt, longd=longd, wdesc=wdesc,
                 descs={k: v.get("d") for k, v in profiles.items() if isinstance(v, dict) and v.get("d")}, themes=themes, peer_map=peer_map)

    labelled = sum(1 for r in rows if r["sec"])
    log(f"Wrote {out_path}: {len(rows)} stocks, {labelled} with sector labels, as of {latest}")
    log(f"Used {STATS['credits']} credits in {STATS['requests']} requests, {(time.monotonic() - t0) / 60:.1f} min")


if __name__ == "__main__":
    try:
        main()
    except PlanError as e:
        log(str(e))
        sys.exit(1)
