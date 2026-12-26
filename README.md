# ETF Momentum Lab

A Streamlit app to backtest, analyse and run a monthly momentum rotation across Indian ETFs/BEES.

## What is inside
| File | Purpose |
|---|---|
| `app.py` | Entry point: sidebar navigation (Present holdings, Backtest, Rules, Strategy settings) |
| `ui_present.py` | Present holdings: target portfolio, entry prices, P&L since entry, pending orders |
| `ui_sector.py` | Sector rotation page (Varsity video strategy): its own settings, backtest, sensitivity, this month's pick |
| `sector_rotation.py` | Sector rotation logic (separate from your ETF rules) |
| `ui_backtest.py` | Backtest: performance, heat map, yearly vs Nifty 50, ETF contribution, trades, risk analytics, log |
| `ui_settings.py` | Strategy settings: data source, dates, universe, weights, regime, costs, capital |
| `ui_rules.py` | Rules page: the full specification and open decisions |
| `ui_state.py` | Shared settings (session state), data loading and the strategy runner |
| `ui_theme.py` | Visual theme (forest-green sidebar, gold accent, serif headings) |
| `engine.py` | Strategy logic: signals, regime filter, backtest, trades, order sizing |
| `analytics.py` | Risk and performance metrics and charts |
| `config.py` | Universe, Yahoo tickers and default parameters |
| `tests/test_sector.py` | Checks for the sector rotation (no look-ahead, gold rule, quarterly calendar, costs, tax) |
| `tests/test_engine.py` | Automated checks (no look-ahead, equal weight, regime, gate, costs) |
| `.streamlit/config.toml` | Light theme |

## Run it on your computer
1. Install Python 3.11 or newer.
2. Open a terminal in this folder and run:
   ```
   pip install -r requirements.txt
   python -m pytest -q tests        # should say: 9 passed
   streamlit run app.py
   ```
3. Your browser opens the app. Pick **Synthetic demo** to see the layout with fake data, or **Yahoo Finance (live)** for real prices.

## Put it on Streamlit Community Cloud (hosting)
1. Create a GitHub repository and upload these files (keep the folder structure).
2. Go to share.streamlit.io, sign in with GitHub, click **New app**.
3. Select the repository, branch `main`, and main file `app.py`, then deploy.
4. You get a public URL like `yourname-etf-momentum.streamlit.app`.

Keep the repository **private** if you do not want the strategy visible to others.

## Data sources and their limits
- **Yahoo Finance (default):** free, but unofficial and occasionally incomplete for Indian ETFs. Some tickers (SMALLCAP, ALPHAETF, the Nifty 500 index) must be verified before you rely on them. Check the **Data & method** tab for coverage and short-history warnings.
- **Upload CSV:** a wide file, first column `Date`, then one column per symbol with daily closes. Use this if Yahoo is wrong or unavailable.
- **Synthetic demo:** random numbers for testing the interface only. Never use it for decisions.

## Using it with real money
- The app never places trades. The **Live signal** tab produces a whole-unit order sheet that you execute manually.
- Prices in the order sheet are the last close in the loaded data, not live quotes. Re-check before ordering.
- Not modelled: taxes, brokerage plans, bid-ask spread on thin ETFs, and slippage beyond the bps input.
- Run it in paper-trading mode for several months before committing capital.

## Assumptions you should review
- Decisions use the last **completed** month-end close. The current unfinished month is never used.
- Weights are decided at month-end t and earned from t to t+1 (no look-ahead).
- Monthly rebalance to target weights; turnover cost = turnover × bps (default 10 bps).
- The 12-month minimum return gate defaults to 0%. This is a proposal, not a confirmed value.
- On regime OFF the whole portfolio moves to LiquidBEES (no fresh buys). Stop-losses are not part of the current rules.

## Disclaimer
Research and education only. This is not investment advice. Past performance does not predict future results. Consult a SEBI-registered investment adviser before investing real money.
