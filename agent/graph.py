"""LangGraph workflow definition connecting extraction, validation, search, response, and lead saving."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    ask_followup_node,
    extract_requirements_node,
    generate_response_node,
    save_lead_node,
    search_properties_node,
    validate_requirements_node,
)
from agent.state import RealEstateAgentState


def route_after_extraction(state: RealEstateAgentState) -> str:
    """Stop cleanly if Gemini extraction failed; otherwise validate requirements."""
    if state.get("error_message"):
        return "error_stop"
    return "validate_requirements"


def route_after_validation(state: RealEstateAgentState) -> str:
    """Branch to property search when requirements are sufficient, else ask a follow-up question."""
    if state.get("requirements_valid"):
        return "search_properties"
    return "ask_followup"


def route_after_response(state: RealEstateAgentState) -> str:
    """Only save the lead if response generation succeeded without API failure."""
    if state.get("error_message"):
        return "error_stop"
    return "save_lead"


def build_real_estate_agent():
    """Compile and return the LangGraph workflow for the Real Estate AI Assistant."""
    workflow = StateGraph(RealEstateAgentState)

    # Register workflow nodes
    workflow.add_node("extract_requirements", extract_requirements_node)
    workflow.add_node("validate_requirements", validate_requirements_node)
    workflow.add_node("ask_followup", ask_followup_node)
    workflow.add_node("search_properties", search_properties_node)
    workflow.add_node("generate_response", generate_response_node)
    workflow.add_node("save_lead", save_lead_node)

    # Define workflow edges and conditional routing
    workflow.add_edge(START, "extract_requirements")

    workflow.add_conditional_edges(
        "extract_requirements",
        route_after_extraction,
        {
            "validate_requirements": "validate_requirements",
            "error_stop": END,
        },
    )

    workflow.add_conditional_edges(
        "validate_requirements",
        route_after_validation,
        {
            "search_properties": "search_properties",
            "ask_followup": "ask_followup",
        },
    )

    workflow.add_edge("ask_followup", END)
    workflow.add_edge("search_properties", "generate_response")

    workflow.add_conditional_edges(
        "generate_response",
        route_after_response,
        {
            "save_lead": "save_lead",
            "error_stop": END,
        },
    )

    workflow.add_edge("save_lead", END)

    return workflow.compile()


def run_customer_enquiry(
    customer_message: str,
    customer_name: str = "",
    contact_number: str = "",
    submission_id: str = "",
    conversation_history: list[dict[str, str]] | None = None,
    existing_requirements: dict[str, Any] | None = None,
    session_lead_id: str | None = None,
) -> RealEstateAgentState:
    """Execute the full LangGraph workflow for one customer enquiry message."""
    agent = build_real_estate_agent()
    initial_state: RealEstateAgentState = {
        "customer_message": customer_message,
        "customer_name": customer_name,
        "contact_number": contact_number,
        "submission_id": submission_id,
        "conversation_history": conversation_history or [],
        "existing_requirements": existing_requirements or {},
        "session_lead_id": session_lead_id,
        "workflow_steps": [],
        "tools_invoked": [],
    }
    return agent.invoke(initial_state)
