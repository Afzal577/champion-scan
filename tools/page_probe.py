"""Open the live page headless and list the Big Gainers Weekly rows (symbols and Last seen only)."""
import json, os
from playwright.sync_api import sync_playwright
req = json.load(open(".github/probe-request.json"))["page"]
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1600, "height": 1000})
    pg.on("console", lambda m: print("console:", m.text[:200]) if m.type == "error" else None)
    pg.goto(req["url"]); 
    pg.evaluate("""(o) => { for (const [k, v] of Object.entries(o)) localStorage.setItem(k, v); }""", req["ls"])
    pg.reload(); pg.fill("#pw", os.environ["SITE_PASSWORD"]); pg.click("button[type=submit]")
    pg.wait_for_timeout(15000)
    print("note:", pg.inner_text(".scbox") if pg.query_selector(".scbox") else "no scbox")
    rows = pg.evaluate("""() => [...document.querySelectorAll('#view table tbody tr')].map(tr => tr.innerText.replace(/\\s+/g, ' ').slice(0, 160))""")
    print("rows", len(rows))
    for r in rows:
        print("ROW", r)
    b.close()
