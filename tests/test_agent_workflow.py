"""Tests for the LangGraph agent workflow, conditional routing, and error handling."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from agent.graph import run_customer_enquiry
from config.settings import PROPERTIES_FILE
from services.gemini_service import GeminiConfigurationError
from services.lead_service import load_leads
from services.property_service import search_properties


def test_agent_executes_full_happy_path_and_saves_lead(tmp_path: Path) -> None:
    """Verify extraction -> validation -> property search -> response -> lead saving."""
    temp_leads = tmp_path / "leads.json"

    extracted_payload = {
        "location": "Mohali",
        "property_type": "Flat",
        "bedrooms": 2,
        "min_budget": None,
        "max_budget": 6500000,
        "other_preferences": None,
        "customer_name": None,
        "contact_number": None,
        "site_visit_requested": False,
        "intent": "property_search",
    }

    with (
        patch("agent.nodes.extract_requirements", return_value=extracted_payload),
        patch(
            "agent.nodes.generate_customer_response",
            return_value="I found two 2 BHK flats in Mohali: Green Valley Homes (₹60 Lakh) and Silver Residency (₹63 Lakh).",
        ),
        patch(
            "agent.nodes.search_properties",
            side_effect=lambda req: search_properties(req, file_path=PROPERTIES_FILE),
        ),
        patch(
            "agent.nodes.save_lead",
            wraps=lambda data: __import__("services.lead_service", fromlist=["save_lead"]).save_lead(
                data, file_path=temp_leads
            ),
        ),
    ):
        result = run_customer_enquiry(
            customer_message="I need a 2 BHK flat in Mohali under 65 lakh.",
            customer_name="Karan Verma",
            submission_id="demo-sub-1",
        )

    assert result["requirements_valid"] is True
    assert result["properties_found_count"] == 2
    assert {p["property_id"] for p in result["matched_properties"]} == {"P001", "P002"}
    assert "property_search_tool" in result["tools_invoked"]
    assert "lead_management_tool" in result["tools_invoked"]
    assert result["lead_saved"] is True
    assert result["saved_lead"]["lead_id"] == "L001"
    assert result["saved_lead"]["customer_name"] == "Karan Verma"
    assert len(load_leads(temp_leads)) == 1


def test_agent_routes_to_followup_when_details_missing(tmp_path: Path) -> None:
    """Verify conditional edge asks a follow-up question instead of guessing or saving incomplete lead."""
    temp_leads = tmp_path / "leads.json"

    incomplete_payload = {
        "location": None,
        "property_type": None,
        "bedrooms": None,
        "min_budget": None,
        "max_budget": None,
        "site_visit_requested": False,
        "intent": "property_search",
    }

    with (
        patch("agent.nodes.extract_requirements", return_value=incomplete_payload),
        patch("agent.nodes.save_lead") as mock_save,
    ):
        result = run_customer_enquiry(customer_message="Hi, I want to buy a property.")

    assert result["requirements_valid"] is False
    assert result["properties_found_count"] == 0
    assert result["lead_saved"] is False
    assert "preferred location" in result["final_response"].lower()
    mock_save.assert_not_called()
    assert not temp_leads.exists()


def test_agent_handles_missing_api_key_without_crashing_or_saving_fake_data(tmp_path: Path) -> None:
    """Verify Gemini configuration errors stop workflow gracefully without saving leads."""
    temp_leads = tmp_path / "leads.json"

    with patch(
        "agent.nodes.extract_requirements",
        side_effect=GeminiConfigurationError("Google Gemini API key is missing."),
    ):
        result = run_customer_enquiry(customer_message="2 BHK flat in Mohali under 65 lakh")

    assert result["error_message"] == "Google Gemini API key is missing."
    assert result["final_response"] == ""
    assert result["lead_saved"] is False
    assert not temp_leads.exists()


def test_agent_updates_session_lead_when_site_visit_requested(tmp_path: Path) -> None:
    """Follow-up site visit request updates existing session lead instead of creating a duplicate."""
    temp_leads = tmp_path / "leads.json"
    from services.lead_service import save_lead, update_lead_status

    existing = save_lead(
        {
            "customer_name": "Karan Verma",
            "location_preference": "Mohali",
            "property_requirement": "2 BHK Flat",
            "max_budget": 6500000,
        },
        file_path=temp_leads,
    )

    followup_payload = {
        "location": "Mohali",
        "property_type": "Flat",
        "bedrooms": 2,
        "max_budget": 6500000,
        "site_visit_requested": True,
        "intent": "site_visit_request",
    }

    with (
        patch("agent.nodes.extract_requirements", return_value=followup_payload),
        patch(
            "agent.nodes.generate_customer_response",
            return_value="Your site visit request for Green Valley Homes has been noted. Our sales team will confirm the timing.",
        ),
        patch(
            "agent.nodes.search_properties",
            side_effect=lambda req: search_properties(req, file_path=PROPERTIES_FILE),
        ),
        patch(
            "agent.nodes.update_lead_status",
            side_effect=lambda lid, status: update_lead_status(lid, status, file_path=temp_leads),
        ),
    ):
        result = run_customer_enquiry(
            customer_message="Please arrange a site visit for Green Valley Homes.",
            existing_requirements={"location": "Mohali", "property_type": "Flat", "bedrooms": 2, "max_budget": 6500000},
            session_lead_id=existing["lead_id"],
            submission_id="demo-sub-2",
        )

    assert result["lead_saved"] is True
    assert result["saved_lead"]["lead_id"] == existing["lead_id"]
    assert result["saved_lead"]["status"] == "Site Visit Requested"
    assert len(load_leads(temp_leads)) == 1

