"""Unit tests for customer lead management services."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import LEADS_FILE
from services.lead_service import (
    get_lead_by_id,
    load_leads,
    save_lead,
    update_lead_status,
)


def test_sample_leads_load() -> None:
    """Verify bundled sample leads.json loads cleanly."""
    leads = load_leads(LEADS_FILE)
    assert len(leads) >= 1
    assert leads[0]["lead_id"] == "L001"


def test_save_lead_creates_file_and_avoids_duplicate_submission(tmp_path: Path) -> None:
    """Saving with the same submission_id twice returns the existing lead without duplicating."""
    lead_file = tmp_path / "leads.json"

    first = save_lead(
        {
            "customer_name": "Aman Gill",
            "contact_number": "+91-9811122233",
            "location_preference": "Mohali",
            "property_requirement": "2 BHK Flat",
            "max_budget": 6500000,
            "enquiry_message": "Looking for 2 BHK flat in Mohali under 65 lakh",
            "matched_property_ids": ["P001", "P002"],
            "submission_id": "sub-12345",
        },
        file_path=lead_file,
    )
    second = save_lead(
        {
            "customer_name": "Aman Gill",
            "location_preference": "Mohali",
            "property_requirement": "2 BHK Flat",
            "max_budget": 6500000,
            "submission_id": "sub-12345",
        },
        file_path=lead_file,
    )

    assert first["lead_id"] == "L001"
    assert second["lead_id"] == "L001"
    assert len(load_leads(lead_file)) == 1


def test_update_lead_status_updates_follow_up_flag(tmp_path: Path) -> None:
    """Updating status to Converted automatically clears follow_up_required."""
    lead_file = tmp_path / "leads.json"
    saved = save_lead(
        {
            "location_preference": "Chandigarh",
            "property_requirement": "3 BHK Flat",
            "max_budget": 9500000,
        },
        file_path=lead_file,
    )
    assert saved["status"] == "New"
    assert saved["follow_up_required"] is True

    updated = update_lead_status("L001", "Site Visit Requested", file_path=lead_file)
    assert updated["status"] == "Site Visit Requested"
    assert updated["follow_up_required"] is True

    closed = update_lead_status("L001", "Converted", file_path=lead_file)
    assert closed["status"] == "Converted"
    assert closed["follow_up_required"] is False

    fetched = get_lead_by_id("L001", file_path=lead_file)
    assert fetched is not None
    assert fetched["status"] == "Converted"


def test_update_lead_status_validation(tmp_path: Path) -> None:
    """Invalid status or unknown lead ID should raise ValueError."""
    lead_file = tmp_path / "leads.json"
    save_lead({"location_preference": "Mohali"}, file_path=lead_file)

    with pytest.raises(ValueError):
        update_lead_status("L001", "Invalid Status", file_path=lead_file)

    with pytest.raises(ValueError):
        update_lead_status("L999", "Contacted", file_path=lead_file)
