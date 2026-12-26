"""ETF Momentum Lab: entry point. Sidebar navigation with four pages.

Run locally:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="ETF Momentum Lab", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

import engine  # noqa: E402

BUILD = "2026-12-26 build F (sector rotation)"
REQUIRED = ["backtest", "live_signal", "trade_log", "trade_summary", "trade_by_etf", "yearly_returns",
            "completed_month_end", "rebalance_orders", "StrategyParams"]
missing = [name for name in REQUIRED if not hasattr(engine, name)]
if missing:
    st.error("Your engine.py is out of date (missing: " + ", ".join(missing) + "). "
             "Delete the old folder, unzip the new file, and copy ALL files from it, including engine.py. "
             "If you use GitHub, overwrite engine.py there too.")
    st.stop()

import ui_backtest  # noqa: E402
import ui_present  # noqa: E402
import ui_rules  # noqa: E402
import ui_sector  # noqa: E402
import ui_settings  # noqa: E402
from ui_theme import inject  # noqa: E402

inject()

with st.sidebar:
    st.markdown("<div style='padding:6px 4px 14px'><div style='font-family:Georgia,serif;font-size:1.25rem;"
                "font-weight:700;color:#fff'>Momentum Lab</div><div style='font-size:.78rem;opacity:.75'>"
                "ETF/BEES rotation · monthly</div></div>", unsafe_allow_html=True)

with st.sidebar:
    st.caption(f"Build: {BUILD}")

nav = st.navigation(
    {
        "Workspace": [
            st.Page(ui_present.render, title="Present holdings", icon="💼", url_path="present", default=True),
            st.Page(ui_backtest.render, title="Backtest", icon="📊", url_path="backtest"),
            st.Page(ui_sector.render, title="Sector rotation", icon="🔄", url_path="sector-rotation"),
            st.Page(ui_rules.render, title="Rules", icon="📖", url_path="rules"),
        ],
        "Configuration": [
            st.Page(ui_settings.render, title="Strategy settings", icon="⚙️", url_path="settings"),
        ],
    },
    position="sidebar",
)
nav.run()
