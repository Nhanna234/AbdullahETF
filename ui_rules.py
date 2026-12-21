"""Rules page: the full strategy specification, in the order the engine applies it."""
import streamlit as st

from ui_theme import header

SECTIONS = [
    ("1", "Universe", [
        "Only the tradable ETFs in Strategy settings are eligible. Their minimum liquidity is ₹1 Cr/day average traded value.",
        "Debt ETFs (G-Sec, SDL, GILT, liquid/cash) and bank ETFs (BANKBEES, PSUBNKBEES, others) are never eligible.",
        "Gold and Silver BEES are eligible. Only one ETF per exposure is kept (the most liquid).",
        "LiquidBEES is used only for parking. It is never ranked.",
    ]),
    ("2", "Calendar", [
        "Decisions (ranking, buys, rank-based sells and resets) are taken at the month-end close of the last completed month.",
        "Stop-losses are checked on every trading day in between, and can fire at any point in the month.",
        "No future prices are used for a decision.",
    ]),
    ("3", "Momentum score", [
        "R3M, R6M, R12M = price return over the last 3, 6 and 12 completed months.",
        "Score = w₃ × R3M + w₆ × R6M + w₁₂ × R12M. Default weights 40% / 35% / 25%. Weights are normalised to 100%.",
    ]),
    ("4", "Eligibility gate", [
        "An ETF is eligible only if its 12-month return is above the minimum (default 5%, user-set).",
        "It also needs enough history for all three lookbacks.",
        "Eligible ETFs are ranked by score, highest first. Ineligible ETFs have no rank.",
    ]),
    ("5", "Regime filter (market gate)", [
        "Regime is ON when the Nifty 500 (^CRSLDX) month-end close is above its 10-month EMA. ON by default.",
        "Regime OFF at a month-end: no fresh buys, and every position is sold to LiquidBEES.",
    ]),
    ("6", "Buy rule", [
        "Fill empty slots with the top-ranked eligible ETFs that are not already held (top 3 by default).",
        "Each new position receives the cash released by sells and any parked cash, split equally across the names bought.",
        "If fewer names qualify than there are empty slots, the rest stays in LiquidBEES until the next month-end.",
    ]),
    ("7", "Sell rules", [
        "Rank sell: a holding is sold at the month-end when its rank falls above the hold band (default 5), or when it "
        "becomes ineligible.",
        "Trailing stop (daily): sold after a 20% fall from its peak close since entry.",
        "Monthly stop (daily): sold after a 10% fall within the calendar month (from the prior month-end close).",
        "Stop-outs are sold at that day's close. Proceeds go to LiquidBEES until the next month-end decision, when they "
        "are reinvested under the buy rule.",
        "A holding that is not sold keeps its weight. Weights drift with price until the reset.",
    ]),
    ("8", "Equal-weight reset", [
        "Once every six months, at the June and December month-ends, each held position is reset to 1/3 of portfolio value. "
        "Cash is the remainder when fewer than three positions are held.",
        "Between resets there is no trimming or topping up.",
    ]),
    ("9", "Costs & execution", [
        "Cost = turnover × (bps + slippage). Defaults: 10 bps and 0.5% slippage, applied to every buy and sell, including stop-outs.",
        "Entry stress test (Backtest page, Yahoo data only): each new purchase is re-priced at the first-day close "
        "or first-day high of its entry month, instead of the prior month-end close. It does not model stop-outs.",
        "Not modelled: taxes, brokerage plans, bid-ask spread on thin ETFs, slippage beyond the bps input.",
        "Execution is manual. The app produces order sheets; it never places trades.",
    ]),
    ("10", "Risk target", [
        "Goal: beat Nifty 50 and Nasdaq-100 (MON100) returns with a maximum drawdown below 15%.",
    ]),
]

OPEN = [
    "Stop-loss levels (20% from peak close, 10% within month) are user-set and can be changed in Strategy settings.",
    "Whether PSU-basket ETFs (CPSEETF) belong in the universe (currently included).",
    "Yahoo data for ^CRSLDX is reported working by the user; verify the history start before reading long backtests.",
]


def render():
    header("Workspace / Rules", "Strategy rules",
           "The exact specification the engine applies. Read this before trusting any number.")
    from ui_state import QUANT_RULES, cfg
    if cfg().get("rule_set") == QUANT_RULES:
        st.info("The Quantinuous replica is selected. The sections below describe your rules. The replica's "
                "rules are: 50/30/20 weights on 63/126/252 trading-day returns; no 5% gate; top 2 equal weight, "
                "re-ranked every month; no stops; NIFTYBEES 200-day SMA regime checked daily (full cash exit "
                "below it); signal on the prior day's close, trade at the next trading day's close; "
                "10 bps cost, slippage off by default.")
    left, right = st.columns([1.6, 1])
    with left:
        for num, title, items in SECTIONS:
            body = "".join(f"<li style='margin:4px 0'>{i}</li>" for i in items)
            st.markdown(f"""<div class="card"><div style="display:flex;gap:12px;align-items:center;margin-bottom:6px">
            <span style="background:#14302a;color:#fff;border-radius:8px;padding:2px 9px;font-weight:700">{num}</span>
            <span class="serif" style="font-size:1.2rem;font-weight:700">{title}</span></div>
            <ul style="margin:0 0 0 18px;color:#1f2a27">{body}</ul></div>""", unsafe_allow_html=True)
    with right:
        open_items = "".join(f"<li style='margin:6px 0'>{i}</li>" for i in OPEN)
        st.markdown(f"""<div class="card" style="border-left:4px solid #b8860b">
        <div class="serif" style="font-size:1.2rem;font-weight:700;margin-bottom:6px">Open decisions</div>
        <ul style="margin:0 0 0 18px">{open_items}</ul></div>""", unsafe_allow_html=True)
        st.markdown("""<div class="card"><div class="serif" style="font-size:1.1rem;font-weight:700">Disclaimer</div>
        <p class="muted" style="margin-top:6px">Research and education only. Not investment advice. Past performance
        does not predict future results. Consult a SEBI-registered investment adviser before investing real money.
        Synthetic demo data must never be used for decisions.</p></div>""", unsafe_allow_html=True)
