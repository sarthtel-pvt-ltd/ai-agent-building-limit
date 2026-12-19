"""Customer Leads section for reviewing enquiries and updating lead statuses."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import CLOSED_LEAD_STATUSES, LEAD_STATUSES
from services.lead_service import get_lead_by_id, load_leads, update_lead_status


def render_leads_page() -> None:
    """Render Section D: Customer Leads Management."""
    st.markdown("## 📋 Customer Leads")
    st.caption("Track AI-captured enquiries and manage follow-up statuses persisted in `data/leads.json`.")

    leads = load_leads()

    if not leads:
        st.info("No customer leads captured yet. Use the AI Customer Assistant to handle a customer enquiry!")
        return

    # Filters
    locations = sorted(
        {str(lead.get("location_preference", "")).strip() for lead in leads if lead.get("location_preference")}
    )

    with st.container(border=True):
        f1, f2 = st.columns(2)
        status_filter = f1.selectbox("Filter by Lead Status", options=["All"] + LEAD_STATUSES)
        location_filter = f2.selectbox("Filter by Location", options=["All"] + locations)

    filtered_leads = [
        lead
        for lead in leads
        if (status_filter == "All" or lead.get("status") == status_filter)
        and (location_filter == "All" or lead.get("location_preference") == location_filter)
    ]

    # Sort newest first
    filtered_leads = sorted(
        filtered_leads,
        key=lambda item: (str(item.get("enquiry_date", "")), str(item.get("lead_id", ""))),
        reverse=True,
    )

    st.markdown(f"### 👥 Leads Directory ({len(filtered_leads)} of {len(leads)})")
    if not filtered_leads:
        st.info("No leads match the selected status/location filter.")
        return

    rows = [
        {
            "Lead ID": lead.get("lead_id"),
            "Customer Name": lead.get("customer_name", "Website Enquiry"),
            "Contact Number": lead.get("contact_number", "Not provided"),
            "Location Preference": lead.get("location_preference", "Any"),
            "Property Requirement": lead.get("property_requirement", ""),
            "Budget": lead.get("budget_display", "Not specified"),
            "Enquiry Date": lead.get("enquiry_date", ""),
            "Lead Status": lead.get("status", "New"),
            "Follow-up Required": "Yes" if lead.get("follow_up_required") else "No",
        }
        for lead in filtered_leads
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.divider()

    # Lead Status Update & Detail Panel
    st.markdown("### ✏️ Update Lead Status & Follow-up")
    lead_options = {
        f"{lead['lead_id']} — {lead.get('customer_name', 'Website Enquiry')} ({lead.get('status', 'New')})": lead["lead_id"]
        for lead in filtered_leads
    }
    selected_label = st.selectbox("Select Lead", options=list(lead_options.keys()))
    selected_lead = get_lead_by_id(lead_options[selected_label])

    if selected_lead:
        detail_col, form_col = st.columns([3, 2], gap="large")

        with detail_col:
            with st.container(border=True):
                st.markdown(f"**{selected_lead['lead_id']} · {selected_lead.get('customer_name')}**")
                st.write(f"**Enquiry Message:** {selected_lead.get('enquiry_message') or 'N/A'}")
                st.write(
                    f"**Requirement:** {selected_lead.get('property_requirement', '-')} in "
                    f"**{selected_lead.get('location_preference', '-')}** "
                    f"({selected_lead.get('budget_display', 'Not specified')})"
                )
                matched = selected_lead.get("matched_property_ids") or []
                st.write(f"**Matched Property IDs:** {', '.join(matched) if matched else 'None'}")
                if selected_lead.get("other_preferences"):
                    st.write(f"**Other Preferences:** {selected_lead['other_preferences']}")

        with form_col:
            with st.form("update_lead_status_form"):
                current_status = selected_lead.get("status", "New")
                default_idx = LEAD_STATUSES.index(current_status) if current_status in LEAD_STATUSES else 0
                new_status = st.selectbox("New Lead Status", options=LEAD_STATUSES, index=default_idx)

                auto_followup = new_status not in CLOSED_LEAD_STATUSES
                follow_up = st.checkbox(
                    "Follow-up Required",
                    value=bool(selected_lead.get("follow_up_required", auto_followup)),
                    help="Automatically cleared when marked Converted or Not Interested unless checked.",
                )
                override_auto = st.checkbox(
                    "Auto-set follow-up based on status",
                    value=True,
                    help="When checked, 'Converted' and 'Not Interested' turn follow-up off automatically.",
                )

                if st.form_submit_button("Save Status Update", type="primary", width="stretch"):
                    try:
                        effective_followup = None if override_auto else follow_up
                        updated = update_lead_status(
                            selected_lead["lead_id"],
                            new_status,
                            follow_up_required=effective_followup,
                        )
                        st.success(
                            f"Updated `{updated['lead_id']}` status to **{updated['status']}** "
                            f"(Follow-up: {'Yes' if updated['follow_up_required'] else 'No'})."
                        )
                        st.rerun()
                    except ValueError as exc:
                        st.error(f"Could not update lead status: {exc}")
