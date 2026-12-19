"""LangGraph state definition for the Real Estate AI Customer Assistant."""

from __future__ import annotations

from typing import Any, Optional, TypedDict


class RealEstateAgentState(TypedDict, total=False):
    """Shared state passed between LangGraph workflow nodes.

    Every node receives the current state dictionary and returns a dictionary
    containing only the fields it updates.
    """

    # User input and session context
    customer_message: str
    customer_name: str
    contact_number: str
    submission_id: str
    conversation_history: list[dict[str, str]]
    existing_requirements: dict[str, Any]
    session_lead_id: Optional[str]

    # Node 1 output: structured requirements extracted by Gemini
    extracted_requirements: dict[str, Any]

    # Node 2 output: requirement validation result
    requirements_valid: bool
    missing_fields: list[str]
    validation_message: str

    # Node 3 output: matching properties returned by the property search tool
    matched_properties: list[dict[str, Any]]
    properties_found_count: int

    # Node 4 output: natural-language customer response
    final_response: str

    # Node 5 output: lead persistence result
    lead_saved: bool
    lead_save_status: str
    saved_lead: Optional[dict[str, Any]]

    # Teaching and debugging visibility for the Streamlit dashboard
    workflow_steps: list[str]
    tools_invoked: list[str]
    error_message: Optional[str]
