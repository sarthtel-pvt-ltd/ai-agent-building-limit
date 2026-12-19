"""Properties Management section for browsing, filtering, viewing, and adding properties."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import AVAILABILITY_STATUSES, PROPERTY_TYPES, format_inr
from services.property_service import add_property, get_property_by_id, load_properties


def render_properties_page() -> None:
    """Render Section C: Properties Management."""
    st.markdown("## 🏢 Properties Management")
    st.caption("Browse, filter, inspect, and add sample real estate listings stored in `data/properties.json`.")

    properties = load_properties()

    # Dynamic filter options derived from JSON data + domain defaults
    locations = sorted({str(p.get("location", "")).strip() for p in properties if p.get("location")})
    prop_types = sorted(
        set(PROPERTY_TYPES)
        | {str(p.get("property_type", "")).strip() for p in properties if p.get("property_type")}
    )

    with st.container(border=True):
        st.markdown("**Filter Properties**")
        f1, f2, f3, f4, f5 = st.columns(5)
        selected_location = f1.selectbox("Location", options=["All"] + locations)
        selected_type = f2.selectbox("Property Type", options=["All"] + prop_types)
        bedroom_choice = f3.selectbox(
            "Bedrooms",
            options=["All", "0 (Plot)", "1 BHK", "2 BHK", "3 BHK", "4+ BHK"],
        )
        selected_availability = f4.selectbox(
            "Availability",
            options=["All"] + AVAILABILITY_STATUSES,
        )

        prices_in_lakh = [float(p.get("price", 0)) / 100_000 for p in properties if p.get("price")]
        max_available_lakh = max(200, int(max(prices_in_lakh, default=150) + 10))
        budget_range = f5.slider(
            "Budget Range (₹ Lakh)",
            min_value=0,
            max_value=max_available_lakh,
            value=(0, max_available_lakh),
            step=5,
        )

    # Apply filters in Python
    filtered = []
    min_inr = budget_range[0] * 100_000
    max_inr = budget_range[1] * 100_000

    for prop in properties:
        if selected_location != "All" and prop.get("location") != selected_location:
            continue
        if selected_type != "All" and prop.get("property_type") != selected_type:
            continue
        if selected_availability != "All" and prop.get("availability") != selected_availability:
            continue

        beds = int(prop.get("bedrooms", 0))
        if bedroom_choice == "0 (Plot)" and beds != 0:
            continue
        elif bedroom_choice == "1 BHK" and beds != 1:
            continue
        elif bedroom_choice == "2 BHK" and beds != 2:
            continue
        elif bedroom_choice == "3 BHK" and beds != 3:
            continue
        elif bedroom_choice == "4+ BHK" and beds < 4:
            continue

        price_val = float(prop.get("price", 0))
        if price_val < min_inr or price_val > max_inr:
            continue

        filtered.append(prop)

    st.markdown(f"### 📋 Property Listings ({len(filtered)} of {len(properties)})")
    if not filtered:
        st.info("No properties match the selected filter criteria.")
    else:
        table_rows = [
            {
                "Property ID": p.get("property_id"),
                "Property Name": p.get("name"),
                "Location": p.get("location"),
                "Property Type": p.get("property_type"),
                "Bedrooms": p.get("bedrooms"),
                "Bathrooms": p.get("bathrooms"),
                "Area (sq. ft.)": p.get("area_sqft"),
                "Price": format_inr(p.get("price")),
                "Availability": p.get("availability"),
            }
            for p in filtered
        ]
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

        # Property Detail View
        st.markdown("### 🔍 Property Detail View")
        option_labels = {
            f"{p['property_id']} — {p['name']} ({p['location']}, {format_inr(p['price'])})": p["property_id"]
            for p in filtered
        }
        chosen_label = st.selectbox("Select a property to inspect", options=list(option_labels.keys()))
        chosen_prop = get_property_by_id(option_labels[chosen_label])
        if chosen_prop:
            with st.container(border=True):
                d_left, d_right = st.columns([3, 1])
                with d_left:
                    st.markdown(f"#### {chosen_prop['name']} (`{chosen_prop['property_id']}`)")
                    st.write(chosen_prop.get("description", "No description available."))
                with d_right:
                    st.metric("Price", format_inr(chosen_prop.get("price")))
                    st.caption(f"Status: **{chosen_prop.get('availability', 'Available')}**")

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Location", chosen_prop.get("location", "-"))
                m2.metric("Type", chosen_prop.get("property_type", "-"))
                m3.metric("Bedrooms", chosen_prop.get("bedrooms", 0))
                m4.metric("Bathrooms", chosen_prop.get("bathrooms", 0))
                m5.metric("Area", f"{chosen_prop.get('area_sqft', 0)} sq. ft.")

    st.divider()

    # Add New Sample Property Form
    with st.expander("➕ Add New Sample Property", expanded=False):
        with st.form("add_property_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            name = c1.text_input("Property Name *", placeholder="e.g., Horizon Heights")
            location = c2.text_input("Location *", placeholder="e.g., Mohali")
            property_type = c3.selectbox("Property Type *", options=PROPERTY_TYPES)

            c4, c5, c6, c7 = st.columns(4)
            bedrooms = c4.number_input("Bedrooms", min_value=0, max_value=15, value=2, step=1)
            bathrooms = c5.number_input("Bathrooms", min_value=0, max_value=15, value=2, step=1)
            area_sqft = c6.number_input("Area (sq. ft.) *", min_value=100, max_value=50000, value=1200, step=50)
            price = c7.number_input("Price (INR) *", min_value=100000, max_value=500000000, value=6200000, step=100000)

            availability = st.selectbox("Availability Status", options=AVAILABILITY_STATUSES)
            description = st.text_area(
                "Description",
                placeholder="Key highlights, amenities, road connectivity, parking, etc.",
            )

            submitted = st.form_submit_button("Save Property", type="primary")
            if submitted:
                try:
                    created = add_property(
                        {
                            "name": name,
                            "location": location,
                            "property_type": property_type,
                            "bedrooms": int(bedrooms),
                            "bathrooms": int(bathrooms),
                            "area_sqft": int(area_sqft),
                            "price": int(price),
                            "availability": availability,
                            "description": description,
                        }
                    )
                    st.success(
                        f"Added property **{created['name']}** (`{created['property_id']}`) at {format_inr(created['price'])}."
                    )
                    st.rerun()
                except ValueError as exc:
                    st.error(f"Could not save property: {exc}")
