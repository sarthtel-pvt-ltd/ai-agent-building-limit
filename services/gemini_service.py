"""Google Gemini API integration service using LangChain Google GenAI."""

from __future__ import annotations

import json
import logging
from typing import Any, Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from config.settings import (
    format_inr,
    get_gemini_model,
    get_gemini_temperature,
    get_google_api_key,
)

logger = logging.getLogger(__name__)


class GeminiServiceError(RuntimeError):
    """Base exception for Gemini service failures."""


class GeminiConfigurationError(GeminiServiceError):
    """Raised when the Gemini API key is missing or not configured."""


class GeminiAPIError(GeminiServiceError):
    """Raised when a Gemini API call fails due to network, auth, or quota issues."""


class ExtractedRequirements(BaseModel):
    """Structured customer real estate requirements extracted by Gemini."""

    location: Optional[str] = Field(
        default=None,
        description="Preferred city or locality (e.g., Mohali, Chandigarh, Zirakpur, Panchkula, Kharar).",
    )
    property_type: Optional[str] = Field(
        default=None,
        description="Normalized property type: Flat, Villa, Builder Floor, Plot, or Penthouse.",
    )
    bedrooms: Optional[int] = Field(
        default=None,
        ge=0,
        le=20,
        description="Number of bedrooms requested (e.g., 2 for '2 BHK'). Null if not mentioned.",
    )
    min_budget: Optional[int] = Field(
        default=None,
        ge=0,
        description="Minimum budget in INR (e.g., 50 lakh = 5000000). Null unless explicitly stated.",
    )
    max_budget: Optional[int] = Field(
        default=None,
        ge=0,
        description="Maximum budget in INR (e.g., 'under 65 lakh' or 'budget of 65 lakh' -> 6500000).",
    )
    other_preferences: Optional[str] = Field(
        default=None,
        description="Additional preferences like parking, ready to move, near airport, park facing.",
    )
    customer_name: Optional[str] = Field(
        default=None,
        description="Customer name if explicitly provided in the message.",
    )
    contact_number: Optional[str] = Field(
        default=None,
        description="Phone or WhatsApp number if explicitly provided in the message.",
    )
    site_visit_requested: bool = Field(
        default=False,
        description="True if the customer asks to schedule, arrange, or book a site visit.",
    )
    intent: Literal["property_search", "site_visit_request", "general_question", "clarification_reply"] = Field(
        default="property_search",
        description="Primary customer intent for this message.",
    )


def is_gemini_configured() -> bool:
    """Return True if a non-placeholder GOOGLE_API_KEY is configured."""
    return bool(get_google_api_key())


def get_gemini_status() -> dict[str, Any]:
    """Return safe configuration metadata for display in the dashboard."""
    configured = is_gemini_configured()
    model = get_gemini_model()
    if configured:
        message = f"Gemini API key detected (Model: {model})."
    else:
        message = (
            "GOOGLE_API_KEY is not configured. Copy .env.example to .env and add your "
            "Google Gemini API key to enable AI responses."
        )
    return {
        "configured": configured,
        "model": model,
        "temperature": get_gemini_temperature(),
        "message": message,
    }


def _create_llm(temperature: float | None = None) -> ChatGoogleGenerativeAI:
    """Create a configured ChatGoogleGenerativeAI instance."""
    api_key = get_google_api_key()
    if not api_key:
        raise GeminiConfigurationError(
            "Google Gemini API key is missing. Add GOOGLE_API_KEY in your .env file "
            "and restart or reload the app."
        )

    model_name = get_gemini_model()
    kwargs: dict[str, Any] = {
        "model": model_name,
        "google_api_key": api_key,
        "max_retries": 1,
        "timeout": 30,
    }
    # Gemini 2.5/3.x+ models use fixed sampling defaults and warn if temperature is passed
    if not model_name.startswith(("gemini-2.5", "gemini-3.", "gemini-4")):
        kwargs["temperature"] = get_gemini_temperature() if temperature is None else temperature

    return ChatGoogleGenerativeAI(**kwargs)


def _format_safe_api_error(exc: Exception) -> str:
    """Convert raw SDK errors into clear user-facing messages without exposing secrets."""
    raw = str(exc)
    lowered = raw.lower()
    if "api_key" in lowered or "api key" in lowered or "permission" in lowered or "401" in lowered or "403" in lowered:
        return (
            "Gemini API authentication failed. Please verify that your GOOGLE_API_KEY "
            "in .env is valid and active."
        )
    if "429" in lowered or "quota" in lowered or "rate limit" in lowered or "resource_exhausted" in lowered:
        return "Gemini API rate limit or quota exceeded. Please wait a moment and try again."
    if "504" in lowered or "deadline_exceeded" in lowered or "timeout" in lowered:
        return (
            f"Gemini model '{get_gemini_model()}' timed out before responding. "
            "Try using GEMINI_MODEL=gemini-3.5-flash-lite in .env for faster responses."
        )
    if "404" in lowered or "not found" in lowered or "not_found" in lowered or "no longer available" in lowered:
        return (
            f"Configured Gemini model '{get_gemini_model()}' is unavailable or not found. "
            "Update GEMINI_MODEL in your .env file to 'gemini-3.5-flash-lite' or 'gemini-3.5-flash'."
        )
    return f"Gemini API request failed: {type(exc).__name__}. Please check your internet connection and API configuration."


def merge_requirements(
    existing: dict[str, Any] | None,
    newly_extracted: dict[str, Any],
) -> dict[str, Any]:
    """Merge newly extracted fields onto prior session requirements without losing context."""
    merged = dict(existing or {})
    for key, value in newly_extracted.items():
        if key == "site_visit_requested":
            merged[key] = bool(merged.get(key, False) or value)
        elif value is not None and value != "":
            merged[key] = value
        elif key not in merged:
            merged[key] = None
    return merged


def extract_requirements(
    customer_message: str,
    existing_requirements: dict[str, Any] | None = None,
    conversation_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Use Gemini structured output to extract real estate requirements from natural language."""
    if not customer_message or not customer_message.strip():
        raise ValueError("Customer message cannot be empty.")

    llm = _create_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(ExtractedRequirements)

    history_lines: list[str] = []
    for item in (conversation_history or [])[-6:]:
        role = item.get("role", "user")
        content = item.get("content", "")
        if content:
            history_lines.append(f"{role.capitalize()}: {content}")
    history_block = "\n".join(history_lines) if history_lines else "None"

    existing_block = json.dumps(existing_requirements, indent=2) if existing_requirements else "None"

    system_prompt = (
        "You are an expert real estate requirement extraction assistant for SarthTel Pvt. Ltd. in India.\n"
        "Extract structured property search criteria from the customer's message.\n\n"
        "Conversion rules for Indian currency:\n"
        "- 1 lakh = 100,000 INR (e.g., '65 lakh' = 6500000, '55L' = 5500000).\n"
        "- 1 crore / Cr = 10,000,000 INR (e.g., '1.2 Cr' = 12000000).\n"
        "- If the user mentions a single budget ceiling like 'budget of 65 lakh', 'under 65 lakh', "
        "or 'around 65 lakh', set max_budget=6500000 and leave min_budget=null.\n"
        "- Only set min_budget when a lower bound or range is explicitly stated (e.g., '50 to 70 lakh' or 'above 60 lakh').\n"
        "- Normalize property_type to one of: Flat, Villa, Builder Floor, Plot, Penthouse (e.g., 'apartment' -> 'Flat', 'house' -> 'Villa').\n"
        "- Set bedrooms to an integer for phrases like '2 BHK' -> 2, '3BHK' -> 3.\n"
        "- Do NOT guess or invent values that the customer did not state or imply."
    )

    user_prompt = (
        f"Previous conversation context:\n{history_block}\n\n"
        f"Previously extracted requirements:\n{existing_block}\n\n"
        f"Latest customer message:\n{customer_message.strip()}"
    )

    try:
        result = structured_llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
    except GeminiServiceError:
        raise
    except Exception as exc:
        logger.warning("Gemini requirement extraction failed: %s", type(exc).__name__)
        raise GeminiAPIError(_format_safe_api_error(exc)) from exc

    extracted_dict = result.model_dump() if isinstance(result, BaseModel) else dict(result)
    return merge_requirements(existing_requirements, extracted_dict)


def generate_customer_response(
    customer_message: str,
    requirements: dict[str, Any],
    matched_properties: list[dict[str, Any]],
    lead_record: dict[str, Any] | None = None,
) -> str:
    """Use Gemini to write a helpful, grounded response strictly from matched JSON properties."""
    llm = _create_llm()

    formatted_matches = [
        {
            "property_id": prop.get("property_id"),
            "name": prop.get("name"),
            "location": prop.get("location"),
            "property_type": prop.get("property_type"),
            "bedrooms": prop.get("bedrooms"),
            "bathrooms": prop.get("bathrooms"),
            "area_sqft": prop.get("area_sqft"),
            "price_inr": prop.get("price"),
            "price_formatted": format_inr(prop.get("price")),
            "availability": prop.get("availability"),
            "description": prop.get("description"),
        }
        for prop in matched_properties
    ]

    site_visit_requested = bool(requirements.get("site_visit_requested"))

    system_prompt = (
        "You are a polite, helpful real estate customer assistant for SarthTel Pvt. Ltd.\n"
        "STRICT GROUNDING RULES:\n"
        "1. ONLY recommend properties present in the 'Matched Properties JSON' list below.\n"
        "2. NEVER invent property names, locations, features, or prices.\n"
        "3. Use the exact prices provided in 'price_formatted' (for example, ₹60 Lakh).\n"
        "4. NEVER claim that a site visit has been booked or confirmed. If the customer asks for a site visit, "
        "state clearly that a site visit request has been noted and our sales team will confirm the schedule.\n"
        "5. If Matched Properties JSON is empty, clearly inform the customer that no exact matching "
        "properties are currently available and ask if they would like to adjust the location, property type, or budget.\n"
        "6. Keep the tone warm, clear, and concise (3-6 sentences or clean bullet points), ending with a helpful next step "
        "such as offering more details or requesting a site visit."
    )

    user_prompt = (
        f"Customer Message:\n{customer_message.strip()}\n\n"
        f"Extracted Requirements:\n{json.dumps(requirements, indent=2)}\n\n"
        f"Site Visit Requested Flag: {site_visit_requested}\n"
        f"Lead Saved Reference: {lead_record.get('lead_id') if lead_record else 'Not saved'}\n\n"
        f"Matched Properties JSON (count={len(formatted_matches)}):\n"
        f"{json.dumps(formatted_matches, indent=2, ensure_ascii=False)}"
    )

    try:
        ai_message = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
    except GeminiServiceError:
        raise
    except Exception as exc:
        logger.warning("Gemini response generation failed: %s", type(exc).__name__)
        raise GeminiAPIError(_format_safe_api_error(exc)) from exc

    content = ai_message.content
    if isinstance(content, list):
        text_parts = [
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ]
        return "".join(text_parts).strip()
    return str(content).strip()
