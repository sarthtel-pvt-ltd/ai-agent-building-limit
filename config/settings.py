"""Centralized configuration and constants for Real Estate AI Assistant."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Base project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROPERTIES_FILE = DATA_DIR / "properties.json"
LEADS_FILE = DATA_DIR / "leads.json"
ENV_FILE = BASE_DIR / ".env"

# Load environment variables from .env if present
load_dotenv(dotenv_path=ENV_FILE, override=False)

# Application Branding
APP_NAME = "Real Estate AI Assistant"
APP_TAGLINE = "AI-Powered Property Enquiry & Lead Sales Assistant"
COMPANY_NAME = "SarthTel Pvt. Ltd."

# Default Gemini Configuration (configurable via .env)
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_TEMPERATURE = 0.2

# Domain Constants
LEAD_STATUSES: list[str] = [
    "New",
    "Contacted",
    "Interested",
    "Site Visit Requested",
    "Site Visit Completed",
    "Converted",
    "Not Interested",
]

PROPERTY_TYPES: list[str] = [
    "Flat",
    "Villa",
    "Builder Floor",
    "Plot",
    "Penthouse",
]

AVAILABILITY_STATUSES: list[str] = [
    "Available",
    "Reserved",
    "Sold",
]

# Statuses that no longer require active sales follow-up
CLOSED_LEAD_STATUSES = {"Converted", "Not Interested"}


def get_google_api_key() -> str:
    """Return the configured Gemini API key from environment variables without logging it."""
    if ENV_FILE.exists():
        load_dotenv(dotenv_path=ENV_FILE, override=True)
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if api_key in {"", "your_api_key_here", "your_gemini_api_key_here"}:
        return ""
    return api_key


def get_gemini_model() -> str:
    """Return the configured Gemini model name."""
    if ENV_FILE.exists():
        load_dotenv(dotenv_path=ENV_FILE, override=True)
    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    return model or DEFAULT_GEMINI_MODEL


def get_gemini_temperature() -> float:
    """Return the configured Gemini temperature value safely."""
    if ENV_FILE.exists():
        load_dotenv(dotenv_path=ENV_FILE, override=True)
    raw = os.getenv("GEMINI_TEMPERATURE", str(DEFAULT_GEMINI_TEMPERATURE)).strip()
    try:
        value = float(raw)
        return max(0.0, min(1.0, value))
    except ValueError:
        return DEFAULT_GEMINI_TEMPERATURE


def format_inr(amount: int | float | None) -> str:
    """Format an INR numeric amount into readable Lakh/Crore notation."""
    if amount is None:
        return "Not specified"
    value = float(amount)
    if value <= 0:
        return "₹0"
    if value >= 10_000_000:
        crore = value / 10_000_000
        formatted = f"{crore:.2f}".rstrip("0").rstrip(".")
        return f"₹{formatted} Cr"
    if value >= 100_000:
        lakh = value / 100_000
        formatted = f"{lakh:.2f}".rstrip("0").rstrip(".")
        return f"₹{formatted} Lakh"
    return f"₹{int(round(value)):,}"
