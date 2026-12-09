#!/usr/bin/env python3
"""Print raw Twelve Data replies (trimmed) for a few test calls listed in .github/probe-request.json "raw"."""
import json, os, requests
KEY = os.environ["TWELVEDATA_API_KEY"]
calls = json.load(open(".github/probe-request.json")).get("raw", [])
for path, params in calls:
    r = requests.get("https://api.twelvedata.com" + path, params={**params, "apikey": KEY}, timeout=30)
    print(path, params, "->", r.text[:2500].replace(KEY, "***"), flush=True)
