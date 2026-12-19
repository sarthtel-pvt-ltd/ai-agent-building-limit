"""LangGraph workflow nodes and Python business tools for the Real Estate AI Agent."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from agent.state import RealEstateAgentState
from config.settings import format_inr
from services.gemini_service import (
    GeminiServiceError,
    extract_requirements,
    generate_customer_response,
)
from services.lead_service import save_lead, update_lead_status
from services.property_service import search_properties


@tool
def property_search_tool(requirements: dict[str, Any]) -> list[dict[str, Any]]:
    """Search available properties in properties.json matching customer requirements."""
    return search_properties(requirements)


@tool
def lead_management_tool(lead_data: dict[str, Any]) -> dict[str, Any]:
    """Save a qualified customer enquiry as a lead in leads.json."""
    return save_lead(lead_data)


def _append_step(state: RealEstateAgentState, step_label: str) -> list[str]:
    """Return a copy of workflow_steps with the new step appended."""
    steps = list(state.get("workflow_steps") or [])
    steps.append(step_label)
    return steps


def _append_tool(state: RealEstateAgentState, tool_name: str) -> list[str]:
    """Return a copy of tools_invoked with the invoked tool appended."""
    tools = list(state.get("tools_invoked") or [])
    if tool_name not in tools:
        tools.append(tool_name)
    return tools


def extract_requirements_node(state: RealEstateAgentState) -> dict[str, Any]:
    """Node 1: Use Gemini to extract structured customer requirements from natural language."""
    message = state.get("customer_message", "").strip()
    existing = state.get("existing_requirements") or {}
    history = state.get("conversation_history") or []

    try:
        extracted = extract_requirements(
            customer_message=message,
            existing_requirements=existing,
            conversation_history=history,
        )
        return {
            "extracted_requirements": extracted,
            "error_message": None,
            "workflow_steps": _append_step(state, "Node 1: Extract Requirements (Gemini)"),
        }
    except GeminiServiceError as exc:
        return {
            "extracted_requirements": existing,
            "error_message": str(exc),
            "final_response": "",
            "lead_saved": False,
            "lead_save_status": "Skipped (AI service unavailable)",
            "workflow_steps": _append_step(state, "Node 1: Extract Requirements (Failed)"),
        }


def validate_requirements_node(state: RealEstateAgentState) -> dict[str, Any]:
    """Node 2: Verify whether sufficient requirements exist to run a property search."""
    req = state.get("extracted_requirements") or {}
    location = str(req.get("location") or "").strip()
    property_type = str(req.get("property_type") or "").strip()
    bedrooms = req.get("bedrooms")
    min_budget = req.get("min_budget")
    max_budget = req.get("max_budget")

    missing: list[str] = []
    if not location:
        missing.append("location")

    has_property_detail = bool(
        property_type
        or (bedrooms is not None and bedrooms > 0)
        or min_budget is not None
        or max_budget is not None
    )
    if not has_property_detail:
        missing.append("property type, bedrooms, or budget")

    # Sufficient when location AND at least one property/budget detail are provided
    is_valid = len(missing) == 0

    if is_valid:
        return {
            "requirements_valid": True,
            "missing_fields": [],
            "validation_message": "Sufficient requirements collected for property search.",
            "workflow_steps": _append_step(state, "Node 2: Validate Requirements (Passed)"),
        }

    return {
        "requirements_valid": False,
        "missing_fields": missing,
        "validation_message": f"Missing details: {', '.join(missing)}.",
        "workflow_steps": _append_step(state, "Node 2: Validate Requirements (Needs Clarification)"),
    }


def ask_followup_node(state: RealEstateAgentState) -> dict[str, Any]:
    """Clarification Node: Ask the customer for missing details instead of guessing."""
    req = state.get("extracted_requirements") or {}
    missing = state.get("missing_fields") or []

    if "location" in missing and len(missing) > 1:
        question = (
            "I would be happy to help you find a suitable property! "
            "Could you please share your **preferred location** (for example, Mohali, Chandigarh, "
            "Zirakpur, Panchkula, or Kharar), along with the **property type or BHK size** and your **budget range**?"
        )
    elif "location" in missing:
        question = (
            "Thank you for sharing your property preference. "
            "Which **location** are you looking in (e.g., Mohali, Chandigarh, Zirakpur, Panchkula, or Kharar)?"
        )
    else:
        location = req.get("location", "your preferred area")
        question = (
            f"Got it — you are looking in **{location}**. "
            "Could you please share your **preferred property type** (Flat, Villa, Builder Floor, or Plot), "
            "**number of bedrooms (BHK)**, or **maximum budget** so I can find the best matches?"
        )

    return {
        "matched_properties": [],
        "properties_found_count": 0,
        "final_response": question,
        "lead_saved": False,
        "lead_save_status": "Pending (Waiting for customer clarification)",
        "workflow_steps": _append_step(state, "Node 2b: Ask Follow-up Question"),
    }


def search_properties_node(state: RealEstateAgentState) -> dict[str, Any]:
    """Node 3: Invoke the Python property search tool against properties.json."""
    requirements = state.get("extracted_requirements") or {}
    matches = property_search_tool.invoke({"requirements": requirements})

    return {
        "matched_properties": matches,
        "properties_found_count": len(matches),
        "tools_invoked": _append_tool(state, "property_search_tool"),
        "workflow_steps": _append_step(
            state, f"Node 3: Search Properties ({len(matches)} found)"
        ),
    }


def generate_response_node(state: RealEstateAgentState) -> dict[str, Any]:
    """Node 4: Use Gemini to generate a grounded natural-language response."""
    message = state.get("customer_message", "")
    requirements = state.get("extracted_requirements") or {}
    matches = state.get("matched_properties") or []

    try:
        response_text = generate_customer_response(
            customer_message=message,
            requirements=requirements,
            matched_properties=matches,
        )
        return {
            "final_response": response_text,
            "error_message": None,
            "workflow_steps": _append_step(state, "Node 4: Generate Response (Gemini)"),
        }
    except GeminiServiceError as exc:
        # Never invent an AI response if Gemini failed
        return {
            "final_response": "",
            "error_message": str(exc),
            "lead_saved": False,
            "lead_save_status": "Skipped (Response generation failed)",
            "workflow_steps": _append_step(state, "Node 4: Generate Response (Failed)"),
        }


def save_lead_node(state: RealEstateAgentState) -> dict[str, Any]:
    """Node 5: Persist the customer enquiry into leads.json using the lead tool."""
    req = state.get("extracted_requirements") or {}
    matches = state.get("matched_properties") or []
    site_visit_requested = bool(req.get("site_visit_requested"))
    session_lead_id = state.get("session_lead_id")

    # If a lead already exists in this conversation and customer now requests a site visit, update it cleanly
    if session_lead_id and site_visit_requested:
        try:
            updated_lead = update_lead_status(session_lead_id, "Site Visit Requested")
            return {
                "lead_saved": True,
                "saved_lead": updated_lead,
                "session_lead_id": updated_lead["lead_id"],
                "lead_save_status": f"Updated existing lead {updated_lead['lead_id']} to 'Site Visit Requested'",
                "tools_invoked": _append_tool(state, "update_lead_status"),
                "workflow_steps": _append_step(state, "Node 5: Update Lead Status"),
            }
        except ValueError:
            pass

    # If a lead was already saved in this conversation and this isn't a new status change, avoid duplicate leads
    if session_lead_id:
        return {
            "lead_saved": True,
            "lead_save_status": f"Enquiry linked to existing conversation lead {session_lead_id}",
            "workflow_steps": _append_step(state, "Node 5: Lead Already Captured in Session"),
        }

    # Build a readable property requirement summary such as "2 BHK Flat"
    req_parts: list[str] = []
    if req.get("bedrooms"):
        req_parts.append(f"{req['bedrooms']} BHK")
    if req.get("property_type"):
        req_parts.append(str(req["property_type"]))
    requirement_summary = " ".join(req_parts).strip() or "Property Enquiry"

    customer_name = (
        str(state.get("customer_name") or "").strip()
        or str(req.get("customer_name") or "").strip()
        or "Website Enquiry"
    )
    contact_number = (
        str(state.get("contact_number") or "").strip()
        or str(req.get("contact_number") or "").strip()
        or "Not provided"
    )

    min_b = req.get("min_budget")
    max_b = req.get("max_budget")
    if min_b is not None and max_b is not None:
        budget_display = f"{format_inr(min_b)} - {format_inr(max_b)}"
    elif max_b is not None:
        budget_display = f"Up to {format_inr(max_b)}"
    elif min_b is not None:
        budget_display = f"From {format_inr(min_b)}"
    else:
        budget_display = "Not specified"

    lead_payload: dict[str, Any] = {
        "customer_name": customer_name,
        "contact_number": contact_number,
        "location_preference": str(req.get("location") or "Any"),
        "property_requirement": requirement_summary,
        "bedrooms": req.get("bedrooms"),
        "property_type": req.get("property_type"),
        "min_budget": min_b,
        "max_budget": max_b,
        "budget_display": budget_display,
        "other_preferences": str(req.get("other_preferences") or ""),
        "enquiry_message": state.get("customer_message", ""),
        "matched_property_ids": [prop["property_id"] for prop in matches if "property_id" in prop],
        "status": "Site Visit Requested" if site_visit_requested else "New",
        "submission_id": state.get("submission_id", ""),
    }

    saved = lead_management_tool.invoke({"lead_data": lead_payload})
    return {
        "lead_saved": True,
        "saved_lead": saved,
        "session_lead_id": saved["lead_id"],
        "lead_save_status": f"Saved as {saved['lead_id']} (Status: {saved['status']})",
        "tools_invoked": _append_tool(state, "lead_management_tool"),
        "workflow_steps": _append_step(state, f"Node 5: Save Lead ({saved['lead_id']})"),
    }
