"""Main entry point for the Real Estate AI Assistant Streamlit application."""

from __future__ import annotations

import streamlit as st

from config.settings import APP_NAME, APP_TAGLINE, COMPANY_NAME
from dashboard.assistant import render_assistant_page
from dashboard.leads import render_leads_page
from dashboard.overview import render_overview_page
from dashboard.properties import render_properties_page
from services.gemini_service import get_gemini_status
from services.lead_service import load_leads
from services.property_service import load_properties


st.set_page_config(
    page_title=f"{APP_NAME} | {COMPANY_NAME}",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle corporate styling for cards, headers, and spacing
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .brand-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        color: #FFFFFF;
        padding: 1.1rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
    }
    .brand-banner h1 {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .brand-banner p {
        margin: 0.25rem 0 0 0;
        font-size: 0.92rem;
        color: #CBD5E1;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 0.9rem 1rem;
        border-radius: 10px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = {
    "📊 Overview Dashboard": render_overview_page,
    "🤖 AI Customer Assistant": render_assistant_page,
    "🏢 Properties Management": render_properties_page,
    "📋 Customer Leads": render_leads_page,
}


def render_sidebar() -> str:
    """Render sidebar navigation, corporate branding, and system health indicators."""
    with st.sidebar:
        st.markdown(f"### 🏢 {APP_NAME}")
        st.caption(f"Developed by **{COMPANY_NAME}**")
        st.divider()

        selected_page = st.radio(
            "Navigation",
            options=list(PAGES.keys()),
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**System Status**")
        gemini_status = get_gemini_status()
        if gemini_status["configured"]:
            st.success(f"Gemini Connected (`{gemini_status['model']}`)")
        else:
            st.warning("Gemini API Key Missing (.env)")

        properties_count = len(load_properties())
        leads_count = len(load_leads())
        c1, c2 = st.columns(2)
        c1.metric("Properties", properties_count)
        c2.metric("Leads", leads_count)

        st.divider()
        st.caption("Workshop Prototype · Python + Streamlit + LangGraph + Gemini + JSON")

    return selected_page


def main() -> None:
    """Render header banner and dispatch to the selected dashboard section."""
    selected_page = render_sidebar()

    st.markdown(
        f"""
        <div class="brand-banner">
            <h1>🏢 {APP_NAME}</h1>
            <p>{APP_TAGLINE} · Developed by <strong>{COMPANY_NAME}</strong></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page_renderer = PAGES[selected_page]
    page_renderer()


if __name__ == "__main__":
    main()
