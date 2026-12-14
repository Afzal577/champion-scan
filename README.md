# Champion Scan

Market Pulse: a personal page showing relative strength (RS) and breadth for sectors and industries, for US and India stocks. You can click a group to see its stocks, and click a stock to open its chart.

- **Data:** Twelve Data (Grow plan): end-of-day prices, plus sector and industry labels.
- **Runs on:** GitHub Actions, every weekday. India updates at 17:00 Dubai time, US at 02:30 Dubai time.
- **Hosted on:** GitHub Pages. The data files are encrypted, so the page only opens with your password.

## Live prices in market hours

`.github/workflows/live.yml` runs `pipeline/live.py` during each US and India session. Every 15 minutes it gets a Twelve Data quote for every rated stock (one credit each), adds today's unfinished candle to the candles the nightly update saved, and works out price, Day %, Week %, RS, the SMA / ADR columns and the Big Gainers / Big Losers / Big Gainers Weekly scans again. The result is encrypted and pushed to the branch `live-us` or `live-in`; the page lays it over the nightly data and shows a green "Live" badge with the time. Avg Vol, sectors, themes, Base Watch and history stay as the nightly update left them. The job starts itself about 35 minutes before each open (with hourly back-ups) and stops after the close.

## What the numbers mean

| Column | Meaning |
|---|---|
| RS 3M / 6M / 12M (stock) | The stock's return over 63 / 126 / 252 trading days, ranked 1–99 against every rated stock in the same market (99 = strongest). |
| RS 3M / 6M / 12M (group) | Average RS of the group's stocks. |
| Breadth | % of the group's stocks with RS of 70 or above, for the chosen window. |
| Avg 50D value | Average of price × volume over the last 50 days, in $ millions (US) or ₹ crores (India). |

A stock is "rated" if it's priced at $1 or more and trades at least $1M a day (US), or is priced at ₹10 or more and trades at least ₹0.5 Cr a day (India). You can change these limits in `pipeline/build.py` under `MARKETS`.

## One-time setup

1. **Add two secrets.** In the repository, go to **Settings → Secrets and variables → Actions → New repository secret**:
   - `TWELVEDATA_API_KEY`: your Twelve Data API key
   - `SITE_PASSWORD`: the password you'll type to open the page
2. **Turn on Pages.** Go to **Settings → Pages → Build and deployment → Source** and choose **GitHub Actions**.
3. **Do the first load.** Go to **Actions → Update Champion Scan → Run workflow**. Set market to `both` and profile minutes to `150`, then run it. It takes about 3–4 hours, because it loads sector and industry labels for every stock once. After that, each nightly run takes about 20 minutes.
4. **Open the page** at `https://<your-github-username>.github.io/champion-scan/` and enter your password. Tick "Remember on this device" so you don't have to type it again.

## Notes

- Sector and industry labels are fetched once per stock and refreshed every 120 days. Newly listed stocks get labelled on the next run.
- Charts are drawn from the same Twelve Data daily prices (400 days per stock), using TradingView's open-source Lightweight Charts library (Apache 2.0, see site/vendor). They open on the daily timeframe with 180 bars.
- Market cap is not included because it isn't available on the Grow plan.
- To test locally without an API key, run `python tests/mock_td.py` and point the builder at it with `TD_BASE_URL=http://127.0.0.1:8765` and `TWELVEDATA_API_KEY=test`.
