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
        "Decisions are taken at the month-end close of the last completed calendar month.",
        "The portfolio is held for the next calendar month, then rebalanced to the new targets.",
        "A month's return runs from one month-end close to the next. No future prices are used for a decision.",
    ]),
    ("3", "Momentum score", [
        "R3M, R6M, R12M = price return over the last 3, 6 and 12 completed months.",
        "Score = w₃ × R3M + w₆ × R6M + w₁₂ × R12M. Default weights 40% / 35% / 25%. Weights are normalised to 100%.",
    ]),
    ("4", "Eligibility gate", [
        "An ETF qualifies only if its 12-month return is above the minimum (default 0%; not yet confirmed).",
        "It also needs enough history for all three lookbacks.",
        "Qualifying ETFs are ranked by score, highest first.",
    ]),
    ("5", "Regime filter", [
        "Regime is ON when the Nifty 500 month-end close is above its 10-month EMA.",
        "Regime OFF: no fresh buys. The whole portfolio moves to LiquidBEES.",
        "App default: filter OFF (pure momentum). Turn it on in Strategy settings; it needs Nifty 500 data.",
    ]),
    ("6", "Portfolio construction", [
        "Hold the top 3 qualifying ETFs at equal weight (one-third each).",
        "Any unfilled slot, when fewer than 3 qualify, is parked in LiquidBEES.",
    ]),
    ("7", "Costs & execution", [
        "Monthly rebalance to target weights. Cost = turnover × (bps + slippage). Defaults: 10 bps and 0.5% slippage, "
        "applied to every buy and sell.",
        "Entry stress test (Backtest page, Yahoo data only): each new purchase is re-priced at the first-day close "
        "or first-day high of its entry month, instead of the prior month-end close.",
        "Not modelled: taxes, brokerage plans, bid-ask spread on thin ETFs, slippage beyond the bps input.",
        "Execution is manual. The app produces order sheets; it never places trades.",
    ]),
    ("8", "Risk target", [
        "Goal: beat Nifty 50 and Nasdaq-100 (MON100) returns with a maximum drawdown below 15%.",
    ]),
]

OPEN = [
    "Exact 12-month minimum return threshold (proposed 0%).",
    "Whether to exit existing positions on regime OFF (current build: yes, full exit to LiquidBEES).",
    "Stop-loss rules (none in the current specification).",
    "Whether PSU-basket ETFs (CPSEETF) belong in the universe (currently included).",
]


def render():
    header("Workspace / Rules", "Strategy rules",
           "The exact specification the engine applies. Read this before trusting any number.")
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
