#!/usr/bin/env python3
"""Does Twelve Data serve today's unfinished US candle, and how fresh? Logs times only (no prices)."""
import datetime as dt, os, requests
KEY = os.environ["TWELVEDATA_API_KEY"]
g = lambda p, **q: requests.get("https://api.twelvedata.com" + p, params={**q, "apikey": KEY}, timeout=30).json()
now = dt.datetime.now(dt.timezone.utc)
print("runner UTC", now.isoformat(timespec="seconds"))
for s in ("AAPL", "NVDA", "SPY"):
    d = g("/time_series", symbol=s, interval="1day", outputsize=2, timezone="UTC")
    print(s, "1day latest dates:", [v["datetime"] for v in d.get("values", [])], d.get("status"), d.get("message", "")[:120])
    m = g("/time_series", symbol=s, interval="1min", outputsize=3, timezone="UTC")
    print(s, "1min latest bars (UTC):", [v["datetime"] for v in m.get("values", [])], m.get("message", "")[:120])
    q = g("/quote", symbol=s)
    ts = q.get("timestamp"); lt = q.get("last_quote_at")
    f = lambda t: dt.datetime.fromtimestamp(int(t), dt.timezone.utc).isoformat(timespec="seconds") if t else None
    print(s, "quote: datetime", q.get("datetime"), "timestamp", f(ts), "last_quote_at", f(lt), "is_market_open", q.get("is_market_open"),
          "lag_min", round((now.timestamp() - int(lt or ts or 0)) / 60, 1) if (lt or ts) else None, q.get("message", "")[:120])
