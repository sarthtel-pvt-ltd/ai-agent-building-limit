"""Unit tests for Gemini integration service (using explicit mocks, no fake API claims)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from services import gemini_service
from services.gemini_service import (
    ExtractedRequirements,
    GeminiAPIError,
    GeminiConfigurationError,
    extract_requirements,
    generate_customer_response,
    merge_requirements,
)


def test_missing_api_key_raises_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify missing or placeholder API keys raise GeminiConfigurationError cleanly."""
    monkeypatch.setenv("GOOGLE_API_KEY", "your_api_key_here")
    assert gemini_service.is_gemini_configured() is False

    status = gemini_service.get_gemini_status()
    assert status["configured"] is False
    assert "your_api_key_here" not in status["message"]

    with pytest.raises(GeminiConfigurationError):
        extract_requirements("I need a 2 BHK flat in Mohali under 65 lakh.")


def test_merge_requirements_preserves_prior_context() -> None:
    """Follow-up answers should enrich prior requirements without wiping earlier fields."""
    prior = {"bedrooms": 2, "property_type": "Flat", "location": None, "max_budget": None}
    updated = merge_requirements(
        prior,
        {"location": "Mohali", "max_budget": 6500000, "bedrooms": None},
    )
    assert updated["bedrooms"] == 2
    assert updated["property_type"] == "Flat"
    assert updated["location"] == "Mohali"
    assert updated["max_budget"] == 6500000


def test_extract_requirements_with_mocked_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify structured extraction invocation and conversion to dict."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-dummy-key-value")

    fake_structured = MagicMock()
    fake_structured.invoke.return_value = ExtractedRequirements(
        location="Mohali",
        property_type="Flat",
        bedrooms=2,
        max_budget=6500000,
    )
    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_structured

    with patch("services.gemini_service.ChatGoogleGenerativeAI", return_value=fake_llm):
        result = extract_requirements("I need a 2 BHK flat in Mohali under 65 lakh.")

    assert result["location"] == "Mohali"
    assert result["property_type"] == "Flat"
    assert result["bedrooms"] == 2
    assert result["max_budget"] == 6500000


def test_api_errors_sanitize_key_and_raise_gemini_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """API exceptions must raise GeminiAPIError without exposing API keys."""
    secret = "AIzaFakeSecret12345"
    monkeypatch.setenv("GOOGLE_API_KEY", secret)

    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = RuntimeError(f"401 invalid api_key {secret}")

    with patch("services.gemini_service.ChatGoogleGenerativeAI", return_value=fake_llm):
        with pytest.raises(GeminiAPIError) as exc_info:
            generate_customer_response("Hello", {"location": "Mohali"}, [])

    assert secret not in str(exc_info.value)
