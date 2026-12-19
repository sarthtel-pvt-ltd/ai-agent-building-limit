"""End-to-end UI tests for the Streamlit application using Streamlit AppTest."""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from config import settings
from services.lead_service import load_leads
from services.property_service import load_properties

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _setup_isolated_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Copy sample JSON data to tmp_path and redirect settings paths for isolated UI testing."""
    temp_props = tmp_path / "properties.json"
    temp_leads = tmp_path / "leads.json"
    shutil.copy(settings.PROPERTIES_FILE, temp_props)
    shutil.copy(settings.LEADS_FILE, temp_leads)
    monkeypatch.setattr(settings, "PROPERTIES_FILE", temp_props)
    monkeypatch.setattr(settings, "LEADS_FILE", temp_leads)
    return temp_props, temp_leads


def test_dashboard_pages_load_without_errors_even_when_api_key_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify all 4 sections render cleanly with zero exceptions when GOOGLE_API_KEY is unset."""
    temp_props, temp_leads = _setup_isolated_data(tmp_path, monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    expected_props = str(len(load_properties(temp_props)))
    expected_leads = str(len(load_leads(temp_leads)))

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Overview metrics should reflect current property and lead counts
    metric_values = [m.value for m in at.metric]
    assert expected_props in metric_values
    assert expected_leads in metric_values

    # Navigate across all sidebar sections
    for nav_label in [
        "🤖 AI Customer Assistant",
        "🏢 Properties Management",
        "📋 Customer Leads",
        "📊 Overview Dashboard",
    ]:
        at.sidebar.radio[0].set_value(nav_label).run()
        assert not at.exception, f"Page '{nav_label}' raised an exception"


def test_ai_assistant_end_to_end_enquiry_saves_lead_and_updates_overview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full demo flow: AI enquiry -> search -> response -> lead saved -> overview updates."""
    _, temp_leads = _setup_isolated_data(tmp_path, monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    initial_count = len(load_leads(temp_leads))
    expected_new_id = f"L{initial_count + 1:03d}"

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
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.sidebar.radio[0].set_value("🤖 AI Customer Assistant").run()
        assert not at.exception

        # Submit customer enquiry via chat_input
        at.chat_input[0].set_value("I need a 2 BHK flat in Mohali under 65 lakh.").run()
        assert not at.exception

        # Verify success message and lead persisted once
        success_texts = [s.value for s in at.success]
        assert any(expected_new_id in txt for txt in success_texts)

        leads_after = load_leads(temp_leads)
        assert len(leads_after) == initial_count + 1
        assert leads_after[-1]["lead_id"] == expected_new_id
        assert leads_after[-1]["location_preference"] == "Mohali"

        # Rerun should NOT create a duplicate lead
        at.run()
        assert len(load_leads(temp_leads)) == initial_count + 1

        # Overview metrics should now reflect the newly added lead
        at.sidebar.radio[0].set_value("📊 Overview Dashboard").run()
        assert not at.exception
        assert str(initial_count + 1) in [m.value for m in at.metric]


def test_properties_add_and_leads_status_update_via_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify adding a property and updating a lead status persist to JSON."""
    temp_props, temp_leads = _setup_isolated_data(tmp_path, monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    initial_props_count = len(load_properties(temp_props))

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    # Add a property in Properties Management
    at.sidebar.radio[0].set_value("🏢 Properties Management").run()
    at.text_input[0].set_value("Skyline Greens")
    at.text_input[1].set_value("Zirakpur")
    at.button[-1].click().run()
    assert not at.exception
    assert len(load_properties(temp_props)) == initial_props_count + 1

    # Update lead status in Customer Leads
    at.sidebar.radio[0].set_value("📋 Customer Leads").run()
    assert not at.exception
    # Update the selected lead's status to Converted
    lead_status_select = [sb for sb in at.selectbox if sb.label == "New Lead Status"][0]
    lead_status_select.set_value("Converted")
    at.button[-1].click().run()
    assert not at.exception

    updated_leads = load_leads(temp_leads)
    assert any(lead["status"] == "Converted" and lead["follow_up_required"] is False for lead in updated_leads)

    # Filter Customer Leads by Converted and verify table still renders cleanly
    status_filter = [sb for sb in at.selectbox if sb.label == "Filter by Lead Status"][0]
    status_filter.set_value("Converted").run()
    assert not at.exception
    assert len(at.dataframe) == 1

    # Filter Properties Management by Mohali and verify table renders matching subset
    at.sidebar.radio[0].set_value("🏢 Properties Management").run()
    loc_filter = [sb for sb in at.selectbox if sb.label == "Location"][0]
    loc_filter.set_value("Mohali").run()
    assert not at.exception
    assert len(at.dataframe) == 1


def test_ai_assistant_api_failure_preserves_existing_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Gemini API failure shows an error cleanly without corrupting leads.json."""
    _, temp_leads = _setup_isolated_data(tmp_path, monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    initial_count = len(load_leads(temp_leads))
    expected_new_id = f"L{initial_count + 1:03d}"
    original_leads = load_leads(temp_leads)

    from services.gemini_service import GeminiAPIError

    with patch(
        "agent.nodes.extract_requirements",
        side_effect=GeminiAPIError("Gemini API rate limit or quota exceeded."),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.sidebar.radio[0].set_value("🤖 AI Customer Assistant").run()
        at.chat_input[0].set_value("I need a 2 BHK flat in Mohali under 65 lakh.").run()
        assert not at.exception
        assert any("quota exceeded" in err.value.lower() for err in at.error)

    assert load_leads(temp_leads) == original_leads

