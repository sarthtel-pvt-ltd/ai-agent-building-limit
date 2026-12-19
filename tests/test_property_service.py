"""Unit tests for property management services."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config.settings import PROPERTIES_FILE
from services.property_service import (
    add_property,
    get_property_by_id,
    load_properties,
    search_properties,
)


def test_sample_properties_dataset_loads_correctly() -> None:
    """Verify the bundled sample properties.json has >= 10 properties including P001-P004."""
    properties = load_properties(PROPERTIES_FILE)
    assert len(properties) >= 10

    ids = {p["property_id"] for p in properties}
    assert {"P001", "P002", "P003", "P004"}.issubset(ids)

    p001 = get_property_by_id("P001", PROPERTIES_FILE)
    assert p001 is not None
    assert p001["name"] == "Green Valley Homes"
    assert p001["location"] == "Mohali"
    assert p001["price"] == 6000000


def test_search_properties_mohali_2bhk_under_65_lakh() -> None:
    """Verify the workshop demo query returns P001 and P002 from Mohali."""
    results = search_properties(
        {
            "location": "Mohali",
            "property_type": "Flat",
            "bedrooms": 2,
            "max_budget": 6500000,
        },
        file_path=PROPERTIES_FILE,
    )
    ids = [prop["property_id"] for prop in results]
    assert set(ids) == {"P001", "P002"}


def test_search_properties_synonym_and_budget_range() -> None:
    """Verify 'apartment' maps to Flat and min/max budget filters work."""
    results = search_properties(
        {
            "location": "Chandigarh",
            "property_type": "apartment",
            "bedrooms": 3,
            "min_budget": 8000000,
            "max_budget": 9500000,
        },
        file_path=PROPERTIES_FILE,
    )
    assert [p["property_id"] for p in results] == ["P003"]


def test_search_excludes_reserved_by_default_but_allows_all() -> None:
    """Reserved properties should not appear in customer search unless requested."""
    available_only = search_properties(
        {"location": "Panchkula", "property_type": "Villa"},
        file_path=PROPERTIES_FILE,
    )
    assert available_only == []

    all_statuses = search_properties(
        {"location": "Panchkula", "property_type": "Villa", "availability": "All"},
        file_path=PROPERTIES_FILE,
    )
    assert [p["property_id"] for p in all_statuses] == ["P010"]


def test_add_property_and_get_by_id(tmp_path: Path) -> None:
    """Adding a valid property persists it safely with an auto-generated ID."""
    prop_file = tmp_path / "properties.json"
    created = add_property(
        {
            "name": "Palm Breeze Residency",
            "location": "Zirakpur",
            "property_type": "Flat",
            "bedrooms": 3,
            "bathrooms": 3,
            "area_sqft": 1550,
            "price": 7200000,
            "availability": "Available",
            "description": "Corner flat with modular kitchen.",
        },
        file_path=prop_file,
    )
    assert created["property_id"] == "P001"
    loaded = get_property_by_id("P001", file_path=prop_file)
    assert loaded is not None
    assert loaded["name"] == "Palm Breeze Residency"


def test_add_property_validation_rejects_invalid_values(tmp_path: Path) -> None:
    """Negative price or missing location should raise ValueError."""
    prop_file = tmp_path / "properties.json"
    with pytest.raises(ValueError):
        add_property(
            {
                "name": "Invalid Home",
                "location": "",
                "property_type": "Flat",
                "bedrooms": 2,
                "bathrooms": 2,
                "area_sqft": 1000,
                "price": -100,
            },
            file_path=prop_file,
        )


def test_missing_and_invalid_json_handled_gracefully(tmp_path: Path) -> None:
    """Missing or corrupt JSON files should not crash load_properties."""
    missing_file = tmp_path / "nested" / "missing_properties.json"
    assert load_properties(missing_file) == []
    assert missing_file.exists()

    corrupt_file = tmp_path / "corrupt_properties.json"
    corrupt_file.write_text("{invalid json content", encoding="utf-8")
    assert load_properties(corrupt_file) == []

    non_list_file = tmp_path / "object_properties.json"
    non_list_file.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    assert load_properties(non_list_file) == []
