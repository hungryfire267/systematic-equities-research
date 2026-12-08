import base64
from calendar import Calendar
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from views.portfolio import load_rebalance_dates, resolve_latest_portfolio_path


def _format_sidebar_date(value) -> str:
    """Format a date-like value for the strategy overview."""
    if value is None:
        return "Not available"

    parsed_date = pd.to_datetime(value, errors="coerce")

    if pd.isna(parsed_date):
        return "Not available"

    return parsed_date.strftime("%d %b %Y")


def _get_strategy_overview(dates: list[pd.Timestamp], rebalance_date) -> dict[str, str]:
    """Read the active strategy details stored by the dashboard pages."""
    selected_configuration = st.session_state.get(
        "selected_configuration",
        {}
    )

    model_key = selected_configuration.get(
        "model_key",
        st.session_state.get(
            "selected_model_key",
            "lightgbm"
        )
    )

    feature_key = selected_configuration.get(
        "feature_key",
        st.session_state.get(
            "selected_feature_key",
            "stock"
        )
    )

    model_names = {
        "dt": "Decision Tree",
        "lightgbm": "LightGBM",
        "xgboost": "XGBoost",
    }

    feature_names = {
        "stock": "Stock Features",
        "market": "Stock + Market",
    }

    selected_model = model_names.get(
        str(model_key).strip().lower(),
        "LightGBM"
    )

    selected_feature_set = feature_names.get(
        str(feature_key).strip().lower(),
        "Stock Features"
    )

    dataset_name = selected_configuration.get(
        "dataset_name", st.session_state.get("dataset_name", "ASX equities")
    )

    return {
        "start_date": _format_sidebar_date(dates[-1] if dates else None),
        "latest_date": _format_sidebar_date(rebalance_date),
        "dataset": str(dataset_name),
        "model": str(selected_model),
        "feature_set": str(selected_feature_set),
    }


def _render_rebalance_calendar(dates: list[pd.Timestamp]) -> pd.Timestamp | None:
    state = st.session_state
    if not dates:
        state.pop("rebalance_date", None)
        state.pop("pending_rebalance_date", None)
        st.popover("Choose another rebalancing date", disabled=True, width="stretch")
        return None

    if state.get("rebalance_date") not in dates:
        state.rebalance_date = dates[0]
    if state.get("pending_rebalance_date") not in dates:
        state.pending_rebalance_date = state.rebalance_date

    available_days = {date.date(): date for date in dates}
    months = pd.period_range(dates[-1], dates[0], freq="M")[::-1].tolist()
    month_key = "rebalance_calendar_month"
    if state.get(month_key) not in months:
        state[month_key] = state.rebalance_date.to_period("M")

    with st.popover("Choose another rebalancing date", width="stretch"):
        with st.container(key="rebalance_calendar"):
            month = st.selectbox(
                "Calendar month", months,
                format_func=lambda value: value.strftime("%B %Y"),
                key=month_key,
            )
            for column, label in zip(st.columns(7, gap=None), ("M", "T", "W", "T", "F", "S", "S")):
                column.markdown(f"**{label}**")

            for week in Calendar().monthdatescalendar(month.year, month.month):
                for column, day in zip(st.columns(7, gap=None), week):
                    if day.month != month.month:
                        continue
                    date = available_days.get(day)
                    if date is None:
                        column.markdown(f"~~{day.day}~~")
                    else:
                        column.button(
                            str(day.day),
                            key=f"rebalance_day_{day.isoformat()}",
                            help=_format_sidebar_date(date),
                            type="primary" if date == state.pending_rebalance_date else "secondary",
                            width="stretch",
                            on_click=state.__setitem__,
                            args=("pending_rebalance_date", date),
                        )

            st.caption(f"Selected in calendar: {_format_sidebar_date(state.pending_rebalance_date)}")
            if st.button("Select", key="apply_rebalance_date", type="primary", width="stretch"):
                state.rebalance_date = state.pending_rebalance_date

    st.caption(f"Rebalance: {_format_sidebar_date(state.rebalance_date)}")
    return state.rebalance_date


def render_sidebar():
    portfolio_path, _, _ = resolve_latest_portfolio_path()
    dates = (
        load_rebalance_dates(portfolio_path, portfolio_path.stat().st_mtime_ns)
        if portfolio_path is not None
        else []
    )

    logo_path = (
        Path(__file__).resolve().parents[1]
        / "assets"
        / "logo.png"
    )

    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] {
            background: #F4F7FB;
        }

        /* Hide radio circles */
        [data-testid="stSidebar"]
        div[role="radiogroup"] label > div:first-child {
            display: none;
        }

        /* Navigation buttons */
        [data-testid="stSidebar"] div[role="radiogroup"] label {
            width: 100%;
            padding: 0.55rem 0.85rem;
            margin-bottom: 0.4rem;
            border-radius: 10px;
            cursor: pointer;
            transition: 0.2s ease;
        }

        [data-testid="stSidebar"] div[role="radiogroup"] {
            padding-bottom: 0.375rem;
        }

        /* Hover */
        [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: #E6EEF8;
            transform: translateX(3px);
        }

        /* Selected item */
        [data-testid="stSidebar"]
        div[role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(
                90deg,
                #1FB7A6 0%,
                #2F80ED 100%
            );
            box-shadow: 0 5px 15px rgba(47, 128, 237, 0.22);
        }

        /* Selected text */
        [data-testid="stSidebar"]
        div[role="radiogroup"] label:has(input:checked) p {
            color: white !important;
            font-weight: 700;
        }

        /* Normal text */
        [data-testid="stSidebar"] div[role="radiogroup"] label p {
            font-size: 0.92rem;
            font-weight: 600;
            color: #223047;
        }

        [data-testid="collapsedControl"] {
            display: none;
        }

        [data-testid="stSidebarCollapseButton"] {
            display: none;
        }

        .nav-label {
            padding-bottom: 0.375rem;
            margin-top: 1.35rem;
            margin-bottom: 0.35rem;
            font-size: 0.7rem;
            font-weight: 800;
            letter-spacing: 0.12em;
            color: #8A99AD;
        }



        :is(
            [data-testid="stSidebarUserContent"],
            [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"]
        ):has(
            > .st-key-sidebar_author,
            > [data-testid="stLayoutWrapper"] > .st-key-sidebar_author
        ) {
            gap: 0.45rem;
        }

        [data-testid="stSidebarUserContent"] .st-key-sidebar_author {
            padding-block: 0.5rem 1.125rem;
        }

        .st-key-rebalance_calendar [data-testid="stColumn"] {
            min-width: 0;
            flex: 1 1 0;
        }

        .st-key-rebalance_calendar [data-testid="stColumn"] button {
            padding-inline: 0;
            min-width: 0;
        }

        .st-key-rebalance_calendar [data-testid="stColumn"] p {
            text-align: center;
        }

        .st-key-rebalance_calendar button[data-testid="stBaseButton-primary"] {
            background-color: #475569;
            border-color: #475569;
            color: #FFFFFF;
        }

        .st-key-rebalance_calendar button[data-testid="stBaseButton-primary"]:is(:hover, :active) {
            background-color: #334155;
            border-color: #334155;
            color: #FFFFFF;
        }

        .st-key-rebalance_calendar button[data-testid="stBaseButton-secondary"] {
            background-color: #FFFFFF;
            border-color: #CBD5E1;
            color: #334155;
        }

        .st-key-rebalance_calendar button[data-testid="stBaseButton-secondary"]:is(:hover, :active) {
            background-color: #F1F5F9;
            border-color: #64748B;
            color: #334155;
        }

        .st-key-rebalance_calendar button:focus-visible {
            outline: 2px solid #64748B;
            outline-offset: 2px;
            box-shadow: none;
        }

        .st-key-rebalance_calendar [data-baseweb="select"] > div:focus-within {
            border-color: #64748B;
        }

        .st-key-rebalance_calendar del {
            color: #64748B;
        }

        .author-card {
            margin-bottom: 0.75rem;
            width: 100%;
            box-sizing: border-box;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.7rem;
            padding: 0.72rem 0.82rem;
            border: 1px solid #D8E0EA;
            border-radius: 12px;
            background: #FFFFFF;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.07);
        }

        .author-card-text {
            color: #334155;
            font-size: 0.72rem;
            font-weight: 750;
            line-height: 1.25;
        }

        .author-github-link {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 1.85rem;
            height: 1.85rem;
            border-radius: 50%;
            color: #0F172A;
            text-decoration: none;
            transition: 0.2s ease;
        }

        .author-github-link:hover {
            background: #EAF1F8;
            transform: translateY(-1px);
        }

        .author-github-icon {
            width: 1.38rem;
            height: 1.38rem;
            display: block;
            object-fit: contain;
        }

        .strategy-overview-card {
            width: 100%;
            box-sizing: border-box;
            padding: 0.78rem 0.82rem;
            border: 1px solid #D8E0EA;
            border-left: 3px solid #64748B;
            border-radius: 12px;
            background: #FFFFFF;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.07);
        }

        .strategy-overview-title {
            display: flex;
            align-items: center;
            gap: 0.42rem;
            margin-bottom: 0.6rem;
            color: #0F172A;
            font-size: 0.68rem;
            font-weight: 850;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }

        .strategy-overview-title-symbol {
            color: #64748B;
            font-size: 0.82rem;
        }

        .strategy-overview-row {
            display: grid;
            grid-template-columns: 3.5rem minmax(0, 1fr);
            gap: 0.45rem;
            align-items: start;
            margin-top: 0.38rem;
            font-size: 0.66rem;
            line-height: 1.4;
        }

        .strategy-overview-label {
            color: #8291A6;
            font-weight: 750;
        }

        .strategy-overview-value {
            color: #334155;
            font-weight: 650;
            overflow-wrap: anywhere;
        }

        .strategy-overview-period {
            margin-top: 0.55rem;
            padding-top: 0.55rem;
            border-top: 1px solid #E2E8F0;
            color: #64748B;
            font-size: 0.62rem;
            line-height: 1.45;
        }

        .strategy-overview-period strong {
            color: #334155;
            font-weight: 750;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    if not logo_path.exists():
        raise FileNotFoundError(
            f"Sidebar logo was not found: {logo_path}"
        )

    with open(logo_path, "rb") as image_file:
        logo_base64 = base64.b64encode(
            image_file.read()
        ).decode()

    with st.sidebar:
        logo_col, title_col = st.columns(
            [1.15, 2.85],
            vertical_alignment="center"
        )

        with logo_col:
            st.markdown(
                f"""
                <div style="
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    height:60px;
                ">
                    <img
                        src="data:image/png;base64,{logo_base64}"
                        style="
                            width:56px;
                            height:56px;
                            object-fit:contain;
                            display:block;
                        "
                    >
                </div>
                """,
                unsafe_allow_html=True
            )

        with title_col:
            st.markdown(
                """
                <div style="
                    display:flex;
                    align-items:center;
                    height:60px;
                    font-size:1.35rem;
                    font-weight:800;
                    line-height:1.1;
                    color:#0F172A;
                ">
                    ASX Equities<br>Platform
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown(
            '<div class="nav-label">NAVIGATION</div>',
            unsafe_allow_html=True
        )

        NAV_OPTIONS = [
            "🪐  Overview",
            "💠  Portfolio",
            "🌊  Backtest Performance",
            "🧩  Model Comparison",
            "✨  Methodology"
        ]

        SLUG_TO_LABEL = {
            "overview": "🪐  Overview",
            "portfolio": "💠  Portfolio",
            "backtest_performance": "🌊  Backtest Performance",
            "model_comparison": "🧩  Model Comparison",
            "methodology": "✨  Methodology",
        }
        LABEL_TO_SLUG = {v: k for k, v in SLUG_TO_LABEL.items()}

        # Seed initial selection from the URL, once per session
        if "nav_page" not in st.session_state:
            url_slug = st.query_params.get("page", "overview")
            st.session_state.nav_page = SLUG_TO_LABEL.get(url_slug, NAV_OPTIONS[0])

        page = st.radio(
            "Navigation",
            options=NAV_OPTIONS,
            label_visibility="collapsed",
            key="nav_page"
        )

        # Keep the URL in sync with whatever is currently selected
        st.query_params["page"] = LABEL_TO_SLUG.get(page, "overview")



        rebalance_date = _render_rebalance_calendar(dates)

        github_svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">
            <path fill="#0F172A" d="M12 0C5.37 0 0 5.37 0 12c0 5.3 3.44 9.8 8.2 11.39.6.11.82-.26.82-.58 0-.29-.01-1.04-.02-2.04-3.34.73-4.04-1.61-4.04-1.61-.55-1.39-1.34-1.76-1.34-1.76-1.09-.75.08-.73.08-.73 1.21.08 1.84 1.24 1.84 1.24 1.07 1.84 2.81 1.31 3.5 1 .11-.78.42-1.31.76-1.61-2.67-.3-5.47-1.33-5.47-5.93 0-1.31.47-2.38 1.24-3.22-.12-.3-.54-1.52.12-3.18 0 0 1.01-.32 3.3 1.23A11.5 11.5 0 0 1 12 6.32c1.02 0 2.04.14 3 .4 2.29-1.55 3.3-1.23 3.3-1.23.66 1.66.24 2.88.12 3.18.77.84 1.24 1.91 1.24 3.22 0 4.61-2.81 5.62-5.49 5.92.43.37.81 1.1.81 2.22 0 1.61-.01 2.9-.01 3.29 0 .32.22.69.82.57A12.01 12.01 0 0 0 24 12c0-6.63-5.37-12-12-12Z"/>
        </svg>
        """.strip()

        github_icon_base64 = base64.b64encode(
            github_svg.encode("utf-8")
        ).decode("utf-8")

        with st.container(key="sidebar_author"):
            st.markdown(
                f"""
                <div class="author-card">
                    <div class="author-card-text">By Gordon Li</div>
                    <a
                        class="author-github-link"
                        href="https://github.com/hungryfire267/systematic-equities-research"
                        target="_blank"
                        rel="noopener noreferrer"
                        aria-label="View Gordon Li's GitHub repository"
                        title="View GitHub repository"
                    >
                        <img
                            class="author-github-icon"
                            src="data:image/svg+xml;base64,{github_icon_base64}"
                            alt="GitHub"
                        >
                    </a>
                </div>
                """,
                unsafe_allow_html=True
            )

        strategy_overview = _get_strategy_overview(dates, rebalance_date)
        with st.container(key="sidebar_strategy"):
            st.html(
                f"""
                <div class="strategy-overview-card">
                    <div class="strategy-overview-title">
                        <span class="strategy-overview-title-symbol">✦</span>
                        <span>Strategy Overview</span>
                    </div>

                    <div class="strategy-overview-row">
                        <div class="strategy-overview-label">Dataset</div>
                        <div class="strategy-overview-value">
                            {escape(strategy_overview["dataset"])}
                        </div>
                    </div>

                    <div class="strategy-overview-row">
                        <div class="strategy-overview-label">Model</div>
                        <div class="strategy-overview-value">
                            {escape(strategy_overview["model"])}
                        </div>
                    </div>

                    <div class="strategy-overview-row">
                        <div class="strategy-overview-label">Features</div>
                        <div class="strategy-overview-value">
                            {escape(strategy_overview["feature_set"])}
                        </div>
                    </div>

                    <div class="strategy-overview-period">
                        Evaluation period:
                        <strong>{escape(strategy_overview["start_date"])}</strong>
                        to
                        <strong>{escape(strategy_overview["latest_date"])}</strong>
                    </div>
                </div>
                """
            )

    return page, rebalance_date
