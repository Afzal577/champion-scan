"""Fake Twelve Data API for local testing (synthetic prices, no real data)."""
import datetime as dt
import json
import random
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

SECTORS = {
    "Technology": ["Software - Infrastructure", "Semiconductors", "Software - Application"],
    "Healthcare": ["Biotechnology", "Medical Devices"],
    "Industrials": ["Airlines", "Railroads", "Integrated Freight & Logistics"],
    "Real Estate": ["REIT - Hotel & Motel", "REIT - Retail"],
    "Consumer Cyclical": ["Lodging", "Restaurants"],
    "Financial Services": ["Banks - Regional", "Insurance - Diversified"],
}
IND = [(s, i) for s, inds in SECTORS.items() for i in inds]

rnd = random.Random(7)
UNIVERSE = {"XNAS": [], "XNYS": [], "XASE": [], "XNSE": [], "XTAI": []}
META = {}
for mic, n in (("XNAS", 180), ("XNYS", 140), ("XASE", 10), ("XNSE", 150), ("XTAI", 120)):
    for k in range(n):
        sym = f"{mic[1:3]}{k:03d}"
        sec, ind = IND[rnd.randrange(len(IND))]
        typ = rnd.choice(["Common Stock"] * 8 + ["REIT", "Warrant"])
        UNIVERSE[mic].append({"symbol": sym, "name": f"{sym} Holdings Ltd", "type": typ, "mic_code": mic})
        drift = rnd.gauss(0.0006, 0.0012) + (0.0008 if sec == "Real Estate" else 0)
        META[sym] = dict(sec=sec, ind=ind, drift=drift, px=rnd.uniform(3, 400) * (80 if mic == "XNSE" else 30 if mic == "XTAI" else 1),
                         vol=rnd.uniform(5e4, 5e6), seed=rnd.randrange(10**9), labelled=rnd.random() > 0.05)


END = dt.date(2026, 11, 30)

# a renamed stock still served under its old symbol, with one day missing (pipeline/dupes.py must keep one row)
UNIVERSE["XNSE"].append({"symbol": "NS002OLD", "name": "NS002 Holdings Ltd", "type": "Common Stock", "mic_code": "XNSE"})
META["NS002OLD"] = dict(META["NS002"], missing="2026-11-12")


def series(sym, n, start=None):
    """n bars ending END (or every weekday since start). Symbols ending 5 stopped trading mid-2024;
    symbols ending 9 were busy in 2022 and have faded to almost nothing (tests the "as of" view)."""
    m = META[sym]
    r = random.Random(m["seed"])
    end = dt.date(2024, 6, 28) if sym.endswith("5") else END
    days, d = [], end
    while (d >= start) if start else (len(days) < n):
        if d.weekday() < 5:
            days.append(d)
        d -= dt.timedelta(days=1)
    days.reverse()
    px, out = m["px"], []
    for k, day in enumerate(days):
        fade = max(0.01, 3 - 3 * k / max(1, len(days) - 1)) if sym.endswith("9") else 1
        px *= 1 + m["drift"] + r.gauss(0, 0.018)
        out.append({"datetime": day.isoformat(), "open": f"{px:.2f}", "high": f"{px*1.01:.2f}",
                    "low": f"{px*0.99:.2f}", "close": f"{px:.2f}", "volume": str(int(m["vol"] * fade * r.uniform(.5, 1.5)))})
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if q.get("apikey") != "test":
            body = {"code": 401, "message": "bad key", "status": "error"}
        elif u.path == "/stocks":
            if q.get("exchange") == "NASDAQ":  # like Twelve Data: Nasdaq rows carry tier MIC codes
                body = {"data": [dict(r, mic_code="XNGS") for r in UNIVERSE["XNAS"]], "status": "ok"}
            elif q.get("exchange"):
                body = {"data": [], "status": "ok"}
            elif q.get("mic_code") == "XNAS":
                body = {"data": UNIVERSE["XNAS"][:5], "status": "ok"}
            else:
                body = {"data": UNIVERSE.get(q.get("mic_code"), []), "status": "ok"}
        elif u.path == "/time_series":
            sym = q["symbol"]
            if sym not in META or sym.endswith("013"):
                body = {"code": 404, "message": "not found", "status": "error"}
            else:
                n = 90 if sym.endswith("7") else int(q.get("outputsize", 30))   # some short histories
                start = dt.date.fromisoformat(q["start_date"][:10]) if q.get("start_date") and not sym.endswith("7") else None
                vals = series(sym, n, start)[-int(q.get("outputsize", 30)):]
                if q.get("interval") in ("1week", "1month"):   # long history: aggregate the daily walk
                    end = q.get("end_date", "9999")[:10]
                    vals = [v for v in vals if v["datetime"] <= end]
                    key = (lambda d: d[:7]) if q["interval"] == "1month" else \
                        (lambda d: (dt.date.fromisoformat(d) - dt.timedelta(days=dt.date.fromisoformat(d).weekday())).isoformat())
                    agg = {}
                    for v in vals:
                        k = key(v["datetime"])
                        if k not in agg:
                            agg[k] = dict(v, datetime=(k + "-01") if len(k) == 7 else k)
                        else:
                            a = agg[k]
                            a["high"] = str(max(float(a["high"]), float(v["high"]))); a["low"] = str(min(float(a["low"]), float(v["low"])))
                            a["close"] = v["close"]; a["volume"] = str(float(a["volume"]) + float(v["volume"]))
                    vals = list(agg.values())
                vals = [v for v in vals if v["datetime"] != META[sym].get("missing")]
                if q.get("order") != "asc":
                    vals.reverse()
                body = {"meta": {"symbol": sym}, "values": vals, "status": "ok"}
        elif u.path == "/exchange_rate":
            body = {"symbol": q.get("symbol"), "rate": "32.0"}
        elif u.path == "/profile":
            m = META.get(q["symbol"], {})
            body = {"symbol": q["symbol"], "sector": m.get("sec", "") if m.get("labelled") else "",
                    "industry": m.get("ind", "") if m.get("labelled") else "",
                    "description": f"{q['symbol']} Holdings Inc. designs, makes and sells {(m.get('ind') or 'assorted').lower()} products and services in the United States and internationally. The company was founded in 1990 and is based in Testville."}
        else:
            body = {"code": 404, "status": "error"}
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8765), H).serve_forever()
