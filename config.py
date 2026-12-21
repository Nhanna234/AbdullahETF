"""Static configuration: universe, data tickers and default strategy parameters.

Edit this file to change the universe. Yahoo tickers use the NSE '.NS' suffix.
Items marked VERIFY need checking against the AMC factsheet / Yahoo symbol before live use.
"""

# Tradable universe (confirmed by user). 'avg_value_cr' is the 126-day average traded value
# measured from NSE volume data on 18-Dec-2026 (approx: avg volume x last close).
UNIVERSE = [
    # symbol,      yahoo,            exposure,                         category,   avg_value_cr, note
    ("NIFTYBEES",  "NIFTYBEES.NS",   "Nifty 50",                       "Broad",    213.0, ""),
    ("JUNIORBEES", "JUNIORBEES.NS",  "Nifty Next 50",                  "Broad",     29.4, ""),
    ("MID150BEES", "MID150BEES.NS",  "Nifty Midcap 150",               "Broad",     18.4, ""),
    ("SMALLCAP",   "SMALLCAP.NS",    "Smallcap (index)",               "Broad",      8.2, "VERIFY index and Yahoo symbol"),
    ("ITBEES",     "ITBEES.NS",      "Nifty IT",                       "Sector",    59.9, ""),
    ("PHARMABEES", "PHARMABEES.NS",  "Nifty Pharma",                   "Sector",    17.0, ""),
    ("AUTOBEES",   "AUTOBEES.NS",    "Nifty Auto",                     "Sector",     7.8, ""),
    ("CONSUMBEES", "CONSUMBEES.NS",  "Nifty Consumption",              "Sector",     1.6, ""),
    ("CPSEETF",    "CPSEETF.NS",     "CPSE (PSU basket, not bank)",    "Thematic",   9.1, ""),
    ("MON100",     "MON100.NS",      "Nasdaq-100",                     "Global",    20.6, ""),
    ("HNGSNGBEES", "HNGSNGBEES.NS",  "Hang Seng",                      "Global",     4.0, ""),
    ("GOLDBEES",   "GOLDBEES.NS",    "Gold",                           "Commodity", 312.0, ""),
    ("SILVERBEES", "SILVERBEES.NS",  "Silver",                         "Commodity", 412.0, ""),
    ("ALPHAETF",   "ALPHAETF.NS",    "Nifty Alpha 50 (index)",         "Broad",      1.3, "VERIFY index and Yahoo symbol"),
    ("BANKBEES",   "BANKBEES.NS",    "Nifty Bank",                     "Sector",   float("nan"), "Replica only: excluded from your rules"),
    ("PSUBNKBEES", "PSUBNKBEES.NS",  "Nifty PSU Bank",                 "Sector",   float("nan"), "Replica only: excluded from your rules"),
    ("INFRABEES",  "INFRABEES.NS",   "Nifty Infrastructure",           "Sector",   float("nan"), "Replica only: liquidity not measured"),
]

CASH_SYMBOL = "LIQUIDBEES"
CASH_YAHOO = "LIQUIDBEES.NS"
CASH_VALUE_CR = 402.7

# Regime index (market breadth / trend proxy). Yahoo symbol for Nifty 500 price index. VERIFY.
REGIME_INDEX = {"name": "NIFTY500", "yahoo": "^CRSLDX"}  # user-verified: ^CRSLDX returns data
BENCHMARKS = {"Nifty 50 (NIFTYBEES)": "NIFTYBEES", "Nasdaq-100 (MON100)": "MON100"}

# Default strategy parameters (user-confirmed where noted)
DEFAULTS = {
    "w3": 0.40,            # confirmed
    "w6": 0.35,            # confirmed
    "w12": 0.25,           # confirmed
    "min_ret_12m": 0.05,  # user-set: 12M return must exceed 5% to qualify
    "hold_rank": 5,       # sell a holding only when its rank falls above 5
    "reset_months": (6, 12),  # equal-weight (1/N) reset at June and December month-ends
    "use_trail_stop": True,
    "trail_stop_pct": 0.20,   # sell after a 20% fall from the peak close since entry (daily)
    "use_month_stop": True,
    "month_stop_pct": 0.10,   # sell after a 10% fall within the month (daily)
    "top_n": 3,            # confirmed (equal weight top 3)
    "ema_span": 10,        # confirmed (Nifty 500 above 10M EMA)
    "cost_bps": 10.0,      # assumption: 0.10% per unit of turnover (brokerage+STT+impact)
    "cash_rate_annual": 0.065,  # fallback yield if LiquidBEES history is missing
    "start": "2020-01-01",
    "risk_free_annual": 0.065,  # for Sharpe / Sortino
}

# Yahoo data availability differs per ETF; the app warns when an ETF has short history.

# ETFs that exist only for the Quantinuous replica; kept out of your own rules by default
REPLICA_ONLY = {"BANKBEES", "PSUBNKBEES", "INFRABEES"}
