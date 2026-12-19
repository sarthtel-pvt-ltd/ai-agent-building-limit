"""AI Customer Assistant conversational page powered by LangGraph and Google Gemini."""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st

from agent.graph import run_customer_enquiry
from config.settings import format_inr
from services.gemini_service import get_gemini_status


DEMO_PROMPTS: list[tuple[str, str]] = [
    ("2 BHK Mohali (< ₹65L)", "I need a 2 BHK flat in Mohali under 65 lakh."),
    ("3 BHK Chandigarh (₹90L)", "I am looking for a 3 BHK flat in Chandigarh around 90 lakh."),
    ("Missing Details (Follow-up)", "Hi, I want to buy a property."),
    ("Request Site Visit", "Please arrange a site visit for Green Valley Homes."),
]


def _init_assistant_state() -> None:
    """Initialize Streamlit session state keys for the AI Customer Assistant."""
    defaults: dict[str, Any] = {
        "assistant_messages": [],
        "assistant_requirements": {},
        "assistant_session_lead_id": None,
        "assistant_customer_name": "",
        "assistant_contact_number": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_conversation() -> None:
    """Clear conversation state so the user can begin a fresh customer enquiry."""
    st.session_state["assistant_messages"] = []
    st.session_state["assistant_requirements"] = {}
    st.session_state["assistant_session_lead_id"] = None


def _process_customer_enquiry(prompt_text: str) -> None:
    """Run the LangGraph workflow once for a submitted customer message and store results."""
    cleaned = prompt_text.strip()
    if not cleaned:
        return

    prior_history = [
        {"role": msg["role"], "content": msg.get("content", "")}
        for msg in st.session_state["assistant_messages"]
        if msg.get("content")
    ]

    st.session_state["assistant_messages"].append(
        {"role": "user", "content": cleaned}
    )

    submission_id = str(uuid.uuid4())
    result = run_customer_enquiry(
        customer_message=cleaned,
        customer_name=st.session_state.get("assistant_customer_name", ""),
        contact_number=st.session_state.get("assistant_contact_number", ""),
        submission_id=submission_id,
        conversation_history=prior_history,
        existing_requirements=st.session_state.get("assistant_requirements", {}),
        session_lead_id=st.session_state.get("assistant_session_lead_id"),
    )

    if not result.get("error_message") and result.get("extracted_requirements"):
        st.session_state["assistant_requirements"] = result["extracted_requirements"]

    if result.get("session_lead_id"):
        st.session_state["assistant_session_lead_id"] = result["session_lead_id"]

    execution_details = {
        "extracted_requirements": result.get("extracted_requirements", {}),
        "workflow_steps": result.get("workflow_steps", []),
        "tools_invoked": result.get("tools_invoked", []),
        "properties_found_count": result.get("properties_found_count", 0),
        "matched_properties": result.get("matched_properties", []),
        "lead_saved": bool(result.get("lead_saved", False)),
        "lead_save_status": result.get("lead_save_status", "Not saved"),
        "saved_lead": result.get("saved_lead"),
        "error_message": result.get("error_message"),
    }

    st.session_state["assistant_messages"].append(
        {
            "role": "assistant",
            "content": result.get("final_response", ""),
            "execution_details": execution_details,
        }
    )


def _render_execution_details(details: dict[str, Any], is_latest: bool) -> None:
    """Render the expandable LangGraph Agent Execution Details panel for students."""
    with st.expander("🔍 Agent Execution Details (LangGraph Trace)", expanded=is_latest):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Extracted Requirements**")
            st.json(details.get("extracted_requirements") or {})
        with c2:
            st.markdown("**Workflow Steps Completed**")
            steps = details.get("workflow_steps") or []
            if steps:
                for idx, step in enumerate(steps, start=1):
                    st.markdown(f"{idx}. `{step}`")
            else:
                st.caption("No steps recorded.")

            tools = details.get("tools_invoked") or []
            st.markdown(
                f"**Tool(s) Invoked:** {', '.join(f'`{t}`' for t in tools) if tools else 'None'}"
            )
            st.markdown(
                f"**Properties Found:** `{details.get('properties_found_count', 0)}`"
            )
            st.markdown(
                f"**Lead Save Status:** `{details.get('lead_save_status', 'Not saved')}`"
            )


def _render_matched_properties(matched_properties: list[dict[str, Any]]) -> None:
    """Display matched properties returned from properties.json as clean cards."""
    if not matched_properties:
        return
    st.markdown("**Matching Properties from Inventory:**")
    cols = st.columns(min(len(matched_properties), 3))
    for idx, prop in enumerate(matched_properties):
        with cols[idx % len(cols)]:
            with st.container(border=True):
                st.markdown(f"**{prop.get('name')}** (`{prop.get('property_id')}`)")
                st.caption(
                    f"📍 {prop.get('location')} · {prop.get('bedrooms')} BHK {prop.get('property_type')}"
                )
                st.markdown(f"**{format_inr(prop.get('price'))}** · {prop.get('area_sqft')} sq. ft.")
                st.caption(f"Status: {prop.get('availability', 'Available')}")


def render_assistant_page() -> None:
    """Render Section B: AI Customer Assistant."""
    _init_assistant_state()

    header_col, action_col = st.columns([4, 1])
    with header_col:
        st.markdown("## 🤖 AI Customer Assistant")
        st.caption(
            "Enter a natural-language customer enquiry to see Gemini extraction, "
            "LangGraph routing, JSON property search, and automatic lead capture."
        )
    with action_col:
        st.write("")
        if st.button("🔄 New Conversation", width="stretch"):
            _reset_conversation()
            st.rerun()

    gemini_status = get_gemini_status()
    if not gemini_status["configured"]:
        st.warning(
            "⚠️ **Google Gemini API key is not configured.** "
            "Copy `.env.example` to `.env`, set `GOOGLE_API_KEY`, and reload this page. "
            "The rest of the dashboard (Overview, Properties, and Leads) works offline without an API key."
        )

    # Optional customer contact inputs for lead capture during workshop demos
    with st.expander("👤 Optional Customer Contact Details (attached to saved lead)", expanded=False):
        c_name, c_phone = st.columns(2)
        st.session_state["assistant_customer_name"] = c_name.text_input(
            "Customer Name",
            value=st.session_state["assistant_customer_name"],
            placeholder="e.g., Ananya Sharma (optional)",
        )
        st.session_state["assistant_contact_number"] = c_phone.text_input(
            "Contact Number",
            value=st.session_state["assistant_contact_number"],
            placeholder="e.g., +91-9876543210 (optional)",
        )

    # Quick demo buttons for effortless classroom projection
    st.markdown("**Quick Workshop Demo Prompts:**")
    demo_cols = st.columns(len(DEMO_PROMPTS))
    clicked_demo_prompt: str | None = None
    for idx, (label, prompt_value) in enumerate(DEMO_PROMPTS):
        if demo_cols[idx].button(label, key=f"demo_btn_{idx}", width="stretch"):
            clicked_demo_prompt = prompt_value

    st.divider()

    # Display conversation history
    messages = st.session_state["assistant_messages"]
    if not messages:
        with st.chat_message("assistant"):
            st.markdown(
                "Hello! Welcome to **SarthTel Pvt. Ltd.** Real Estate Assistant. "
                "Tell me what kind of property you are looking for — for example:\n\n"
                "> *“I need a 2 BHK flat in Mohali under 65 lakh.”*"
            )

    for idx, msg in enumerate(messages):
        is_latest = idx == len(messages) - 1
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                details = msg.get("execution_details") or {}
                error_msg = details.get("error_message")
                if error_msg:
                    st.error(f"❌ {error_msg}")
                elif msg.get("content"):
                    st.markdown(msg["content"])

                _render_matched_properties(details.get("matched_properties") or [])

                lead_status = details.get("lead_save_status")
                if details.get("lead_saved"):
                    st.success(f"✅ Lead Saved: {lead_status}")
                elif lead_status and not error_msg:
                    st.info(f"ℹ️ Lead Status: {lead_status}")

                if details:
                    _render_execution_details(details, is_latest=is_latest)

    # Chat input
    user_input = st.chat_input(
        "Type a customer enquiry (e.g., 'I am looking for a 2 BHK flat in Mohali with a budget of 65 lakh')..."
    )

    submitted_prompt = clicked_demo_prompt or user_input
    if submitted_prompt:
        with st.spinner("Running LangGraph AI Agent workflow..."):
            _process_customer_enquiry(submitted_prompt)
        st.rerun()
