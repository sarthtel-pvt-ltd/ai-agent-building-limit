"""Overview Dashboard section showing live metrics and business summaries."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import AVAILABILITY_STATUSES, LEAD_STATUSES, format_inr
from services.lead_service import load_leads
from services.property_service import load_properties


def render_overview_page() -> None:
    """Render Section A: Overview Dashboard calculated dynamically from JSON files."""
    st.markdown("## 📊 Overview Dashboard")
    st.caption(
        "Real-time business snapshot calculated dynamically from `data/properties.json` and `data/leads.json`."
    )

    properties = load_properties()
    leads = load_leads()

    total_properties = len(properties)
    available_properties = sum(
        1 for p in properties if str(p.get("availability", "")).lower() == "available"
    )
    total_leads = len(leads)
    new_enquiries = sum(1 for lead in leads if str(lead.get("status", "")) == "New")
    follow_ups_required = sum(1 for lead in leads if bool(lead.get("follow_up_required")))

    # Top KPI Metric Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            label="Total Properties",
            value=total_properties,
            delta=f"{available_properties} Available",
        )
    with col2:
        st.metric(
            label="Total Customer Leads",
            value=total_leads,
            delta=f"{sum(1 for l in leads if l.get('status') == 'Converted')} Converted",
        )
    with col3:
        st.metric(
            label="New Enquiries",
            value=new_enquiries,
            delta="Awaiting first contact" if new_enquiries else "All caught up",
        )
    with col4:
        st.metric(
            label="Follow-ups Required",
            value=follow_ups_required,
            delta="Active pipeline" if follow_ups_required else "None pending",
        )

    st.divider()

    # Row 1: Recent Customer Enquiries & Latest Leads
    left_col, right_col = st.columns(2, gap="large")

    sorted_leads = sorted(
        leads,
        key=lambda item: (str(item.get("enquiry_date", "")), str(item.get("lead_id", ""))),
        reverse=True,
    )

    with left_col:
        st.subheader("💬 Recent Customer Enquiries")
        if not sorted_leads:
            st.info("No customer enquiries recorded yet. Try the AI Customer Assistant!")
        else:
            for lead in sorted_leads[:5]:
                enquiry_text = lead.get("enquiry_message") or lead.get("property_requirement") or "Enquiry"
                with st.container(border=True):
                    top_a, top_b = st.columns([3, 1])
                    top_a.markdown(
                        f"**{lead.get('lead_id')} · {lead.get('customer_name', 'Website Enquiry')}**"
                    )
                    top_b.caption(f"🗓️ {lead.get('enquiry_date', '-')}")
                    st.write(f"“{enquiry_text}”")
                    st.caption(
                        f"📍 {lead.get('location_preference', 'Any')}  |  "
                        f"💰 {lead.get('budget_display', 'Not specified')}  |  "
                        f"🏷️ Status: **{lead.get('status', 'New')}**"
                    )

    with right_col:
        st.subheader("📋 Latest Leads")
        if not sorted_leads:
            st.info("No leads available yet.")
        else:
            latest_rows = [
                {
                    "Lead ID": lead.get("lead_id", ""),
                    "Customer": lead.get("customer_name", "Website Enquiry"),
                    "Requirement": lead.get("property_requirement", ""),
                    "Location": lead.get("location_preference", ""),
                    "Budget": lead.get("budget_display", ""),
                    "Status": lead.get("status", "New"),
                    "Follow-up": "Yes" if lead.get("follow_up_required") else "No",
                }
                for lead in sorted_leads[:8]
            ]
            st.dataframe(
                pd.DataFrame(latest_rows),
                width="stretch",
                hide_index=True,
            )

    st.divider()

    # Row 2: Lead Status Summary & Property Availability Summary
    summary_left, summary_right = st.columns(2, gap="large")

    with summary_left:
        st.subheader("📈 Lead Status Summary")
        status_counts = [
            {
                "Lead Status": status,
                "Count": sum(1 for lead in leads if lead.get("status") == status),
            }
            for status in LEAD_STATUSES
        ]
        status_df = pd.DataFrame(status_counts)
        st.dataframe(status_df, width="stretch", hide_index=True)
        if leads:
            st.bar_chart(status_df.set_index("Lead Status"), height=220)

    with summary_right:
        st.subheader("🏠 Property Availability Summary")
        avail_counts = [
            {
                "Availability": status,
                "Properties": sum(
                    1
                    for prop in properties
                    if str(prop.get("availability", "")).lower() == status.lower()
                ),
            }
            for status in AVAILABILITY_STATUSES
        ]
        avail_df = pd.DataFrame(avail_counts)
        st.dataframe(avail_df, width="stretch", hide_index=True)

        if properties:
            loc_summary = (
                pd.DataFrame(properties)
                .groupby("location", as_index=False)
                .agg(
                    Properties=("property_id", "count"),
                    Avg_Price=("price", "mean"),
                )
            )
            loc_summary["Avg. Price"] = loc_summary["Avg_Price"].apply(format_inr)
            loc_summary = loc_summary.rename(columns={"location": "Location"})[
                ["Location", "Properties", "Avg. Price"]
            ]
            st.markdown("**Inventory by Location**")
            st.dataframe(loc_summary, width="stretch", hide_index=True)
