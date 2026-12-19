"""Reusable customer lead management functions independent of UI and agent frameworks."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from config import settings
from config.settings import CLOSED_LEAD_STATUSES, LEAD_STATUSES, format_inr
from services.storage import read_json_list, write_json_list


def _generate_next_lead_id(existing_leads: list[dict[str, Any]]) -> str:
    """Generate the next sequential lead ID such as L005."""
    max_num = 0
    for lead in existing_leads:
        lead_id = str(lead.get("lead_id", "")).strip()
        match = re.fullmatch(r"L(\d+)", lead_id, re.IGNORECASE)
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"L{max_num + 1:03d}"


def _format_budget_display(min_budget: int | float | None, max_budget: int | float | None) -> str:
    """Build a human-friendly budget summary string in INR."""
    if min_budget is not None and max_budget is not None:
        return f"{format_inr(min_budget)} - {format_inr(max_budget)}"
    if max_budget is not None:
        return f"Up to {format_inr(max_budget)}"
    if min_budget is not None:
        return f"From {format_inr(min_budget)}"
    return "Not specified"


def load_leads(file_path: Path | None = None) -> list[dict[str, Any]]:
    """Load all customer leads from the JSON data file."""
    return read_json_list(file_path or settings.LEADS_FILE)


def get_lead_by_id(
    lead_id: str,
    file_path: Path | None = None,
) -> dict[str, Any] | None:
    """Return a single lead dictionary matching the given ID, or None if not found."""
    if not lead_id or not isinstance(lead_id, str):
        return None
    target_id = lead_id.strip().upper()
    for lead in load_leads(file_path=file_path):
        if str(lead.get("lead_id", "")).strip().upper() == target_id:
            return lead
    return None


def save_lead(
    lead_data: dict[str, Any],
    file_path: Path | None = None,
) -> dict[str, Any]:
    """Validate and persist a new customer enquiry as a lead in leads.json.

    If an optional 'submission_id' matches an already-saved lead, that existing
    record is returned instead of creating a duplicate lead.
    """
    if not isinstance(lead_data, dict):
        raise ValueError("Lead data must be a dictionary.")

    target_file = file_path or settings.LEADS_FILE
    leads = load_leads(file_path=target_file)

    # Idempotency check to ensure a single enquiry submission never creates duplicates
    submission_id = str(lead_data.get("submission_id") or "").strip()
    if submission_id:
        for existing in leads:
            if str(existing.get("submission_id") or "").strip() == submission_id:
                return existing

    raw_status = str(lead_data.get("status") or "New").strip()
    status_lookup = {s.lower(): s for s in LEAD_STATUSES}
    if raw_status.lower() not in status_lookup:
        raise ValueError(
            f"Invalid lead status '{raw_status}'. Must be one of: {', '.join(LEAD_STATUSES)}."
        )
    status = status_lookup[raw_status.lower()]

    lead_id = str(lead_data.get("lead_id") or "").strip().upper()
    if not lead_id:
        lead_id = _generate_next_lead_id(leads)
    elif any(str(item.get("lead_id", "")).strip().upper() == lead_id for item in leads):
        raise ValueError(f"Lead ID '{lead_id}' already exists.")

    customer_name = str(lead_data.get("customer_name") or "").strip() or "Website Enquiry"
    contact_number = str(lead_data.get("contact_number") or "").strip() or "Not provided"
    location_preference = str(lead_data.get("location_preference") or "").strip() or "Any"
    property_requirement = str(lead_data.get("property_requirement") or "").strip() or "General Enquiry"

    min_budget = lead_data.get("min_budget")
    max_budget = lead_data.get("max_budget")
    min_budget_val = int(float(min_budget)) if min_budget not in (None, "") else None
    max_budget_val = int(float(max_budget)) if max_budget not in (None, "") else None

    budget_display = str(lead_data.get("budget_display") or "").strip()
    if not budget_display:
        budget_display = _format_budget_display(min_budget_val, max_budget_val)

    enquiry_date = str(lead_data.get("enquiry_date") or "").strip()
    if not enquiry_date:
        enquiry_date = datetime.now().strftime("%Y-%m-%d %H:%M")

    matched_ids = lead_data.get("matched_property_ids") or []
    if not isinstance(matched_ids, list):
        matched_ids = [str(matched_ids)]

    follow_up_raw = lead_data.get("follow_up_required")
    if isinstance(follow_up_raw, bool):
        follow_up_required = follow_up_raw
    else:
        follow_up_required = status not in CLOSED_LEAD_STATUSES

    new_lead: dict[str, Any] = {
        "lead_id": lead_id,
        "customer_name": customer_name,
        "contact_number": contact_number,
        "location_preference": location_preference,
        "property_requirement": property_requirement,
        "bedrooms": lead_data.get("bedrooms"),
        "property_type": lead_data.get("property_type"),
        "min_budget": min_budget_val,
        "max_budget": max_budget_val,
        "budget_display": budget_display,
        "other_preferences": str(lead_data.get("other_preferences") or "").strip(),
        "enquiry_message": str(lead_data.get("enquiry_message") or "").strip(),
        "matched_property_ids": [str(pid) for pid in matched_ids],
        "enquiry_date": enquiry_date,
        "status": status,
        "follow_up_required": follow_up_required,
    }
    if submission_id:
        new_lead["submission_id"] = submission_id

    leads.append(new_lead)
    write_json_list(target_file, leads)
    return new_lead


def update_lead_status(
    lead_id: str,
    status: str,
    follow_up_required: bool | None = None,
    file_path: Path | None = None,
) -> dict[str, Any]:
    """Update a lead's status (and follow-up flag) and persist to leads.json."""
    if not lead_id or not isinstance(lead_id, str):
        raise ValueError("Lead ID is required.")

    raw_status = str(status or "").strip()
    status_lookup = {s.lower(): s for s in LEAD_STATUSES}
    if raw_status.lower() not in status_lookup:
        raise ValueError(
            f"Invalid lead status '{raw_status}'. Must be one of: {', '.join(LEAD_STATUSES)}."
        )
    canonical_status = status_lookup[raw_status.lower()]

    target_file = file_path or settings.LEADS_FILE
    leads = load_leads(file_path=target_file)
    target_id = lead_id.strip().upper()

    for lead in leads:
        if str(lead.get("lead_id", "")).strip().upper() == target_id:
            lead["status"] = canonical_status
            if follow_up_required is not None:
                lead["follow_up_required"] = bool(follow_up_required)
            else:
                lead["follow_up_required"] = canonical_status not in CLOSED_LEAD_STATUSES
            write_json_list(target_file, leads)
            return lead

    raise ValueError(f"Lead '{lead_id}' not found.")
