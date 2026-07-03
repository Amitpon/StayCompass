import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import common

st.set_page_config(page_title="StayCompass - Trip Finder", layout="wide", page_icon="static/logo.png")

font_scale, high_contrast, large_targets = common.render_appearance_controls()
common.inject_theme_css(font_scale, high_contrast, large_targets)

st.image("static/logo.png", width=220)
st.caption("Tell us your budget and preferences - we'll rank the best city and neighbourhood candidates "
           "using our trained price model")



top_col1, top_col2, top_col3 = st.columns(3)

budget_col1, budget_col2 = top_col1.columns(2)
budget_min = budget_col1.number_input("Budget min (EUR / night)", min_value=0.0, value=0.0, step=10.0)
budget_max = budget_col2.number_input("Budget max (EUR / night)", min_value=0.0, value=200.0, step=10.0)
if budget_min > budget_max:
    budget_min, budget_max = budget_max, budget_min

city_choice = top_col2.selectbox("City", ["Any city"] + common.CITIES)


@st.cache_data
def room_type_counts(city: str | None) -> pd.Series:
    cities = common.CITIES if city is None else [city]
    counts = pd.Series(0, index=common.ROOM_TYPES, dtype=int)
    for c in cities:
        counts = counts.add(common.load_listings(c)["room_type"].value_counts(), fill_value=0)
    return counts.astype(int)


_rt_counts = room_type_counts(None if city_choice == "Any city" else city_choice)
room_types = top_col3.multiselect(
    "Room type", common.ROOM_TYPES, default=[], help="Leave empty for no preference"
)
top_col3.caption(" · ".join(f"{rt} ({_rt_counts.get(rt, 0):,})" for rt in common.ROOM_TYPES))

st.sidebar.header("Advanced filters")

exclude_cities = st.sidebar.multiselect(
    "Exclude cities", [c for c in common.CITIES if c != city_choice]
)

neighbourhood_choice = []
exclude_neighbourhoods = []
if city_choice != "Any city":
    city_listings = common.load_listings(city_choice)
    all_neighbourhoods = sorted(city_listings["neighbourhood"].dropna().unique())
    neighbourhood_choice = st.sidebar.multiselect(
        "Neighbourhood", all_neighbourhoods, default=[], help="Leave empty for no preference"
    )
    exclude_neighbourhoods = st.sidebar.multiselect(
        "Exclude neighbourhoods", [n for n in all_neighbourhoods if n not in neighbourhood_choice]
    )

split_by_room_type = st.sidebar.checkbox("Split results by room type", value=False)

group_by_city = False
if city_choice == "Any city":
    group_by_city = st.sidebar.toggle("Group by city", value=False,
                                       help="Compare all 16 cities side by side instead of per-neighbourhood")

sort_options = {
    "Lowest predicted price": "predicted_price",
    "Best deal (predicted vs listed gap)": "deal_gap",
    "Most listings": "listings",
    "Closest to landmark": "distance_km",
}
if split_by_room_type:
    sort_options["Room type"] = "room_type"
sort_field = st.sidebar.selectbox("Sort by", list(sort_options.keys()))
sort_desc = st.sidebar.toggle(
    "Descending", value=sort_options[sort_field] in ("deal_gap", "listings")
)

if city_choice == "Any city":
    candidate_cities = [c for c in common.CITIES if c not in exclude_cities]
else:
    candidate_cities = [] if city_choice in exclude_cities else [city_choice]

single_room_type = room_types[0] if len(room_types) == 1 else None

try:
    rows = []
    failed_cities = []
    for c in candidate_cities:
        try:
            df = common.load_city_agg(c)  # pre-aggregated (neighbourhood × room_type)
            if room_types:
                df = df[df["room_type"].isin(room_types)]
            if city_choice != "Any city":
                if neighbourhood_choice:
                    df = df[df["neighbourhood"].isin(neighbourhood_choice)]
                if exclude_neighbourhoods:
                    df = df[~df["neighbourhood"].isin(exclude_neighbourhoods)]
            if df.empty:
                continue
            if group_by_city and split_by_room_type:
                # City × room type: one row per room type within the city
                grouped = df.groupby("room_type").agg(
                    predicted_price=("predicted_price", "median"),
                    listed_price=("listed_price", "median"),
                    listings=("listings", "sum"),
                    distance_km=("distance_km", "median"),
                ).reset_index()
                grouped["neighbourhood"] = "-"
                grouped["city"] = c
            elif group_by_city:
                grouped = pd.DataFrame([{
                    "neighbourhood": "-",
                    "room_type": single_room_type if single_room_type else "Mixed",
                    "predicted_price": df["predicted_price"].median(),
                    "listed_price": df["listed_price"].median(),
                    "listings": df["listings"].sum(),
                    "distance_km": df["distance_km"].median(),
                    "city": c,
                }])
            elif split_by_room_type:
                grouped = df.copy()
                grouped["city"] = c
            else:
                grouped = df.groupby("neighbourhood").agg(
                    predicted_price=("predicted_price", "median"),
                    listed_price=("listed_price", "median"),
                    listings=("listings", "sum"),
                    distance_km=("distance_km", "median"),
                ).reset_index()
                grouped["room_type"] = single_room_type if single_room_type else "Mixed"
                grouped["city"] = c
            rows.append(grouped)
        except Exception:
            failed_cities.append(c)

    if failed_cities:
        st.warning(f"Couldn't load data for: {', '.join(failed_cities)} - showing results for the rest.")

    if rows:
        results = pd.concat(rows, ignore_index=True)
        results = results[results["predicted_price"].between(budget_min, budget_max)]
        results["deal_gap"] = results["predicted_price"] - results["listed_price"]
    else:
        results = pd.DataFrame(columns=["neighbourhood", "room_type", "predicted_price", "listed_price",
                                         "listings", "distance_km", "city", "deal_gap"])

    if not results.empty:
        results = results.sort_values(sort_options[sort_field], ascending=not sort_desc)
        results = results.reset_index(drop=True)

    results["highlight"] = ""
    if not results.empty:
        cheapest_idx = results["predicted_price"].idxmin()
        results.loc[cheapest_idx, "highlight"] = "🏆 Lowest price"

        deal_candidates = results[results["listings"] >= 3].copy()
        if not deal_candidates.empty:
            lo, hi = deal_candidates["predicted_price"].min(), deal_candidates["predicted_price"].max()
            price_norm = (
                (deal_candidates["predicted_price"] - lo) / (hi - lo) * 100
                if hi > lo else pd.Series(0.0, index=deal_candidates.index)
            )
            deal_candidates["score"] = 100 - price_norm - 5 * deal_candidates["distance_km"]
            top3 = deal_candidates.sort_values("score", ascending=False).head(3)
            medals = ["🥇 Best deal", "🥈 2nd best deal", "🥉 3rd best deal"]
            for idx, medal in zip(top3.index, medals):
                existing = results.loc[idx, "highlight"]
                results.loc[idx, "highlight"] = (existing + " / " + medal).strip(" /") if existing else medal

    st.sidebar.caption("Predicted price distribution (candidates)")
    if rows:
        hist_source = pd.concat(rows, ignore_index=True)["predicted_price"].dropna()
        if not hist_source.empty:
            hist_counts, hist_edges = np.histogram(hist_source, bins=15)
            st.sidebar.bar_chart(pd.Series(hist_counts, index=hist_edges[:-1].round(0)), height=80)

    single_neighbourhood = neighbourhood_choice[0] if len(neighbourhood_choice) == 1 else None
    top_neighbourhood = results.iloc[0]["neighbourhood"] if not results.empty else None
    if top_neighbourhood == "-":
        top_neighbourhood = None
    book_neighbourhood = single_neighbourhood or top_neighbourhood
    top_city = results.iloc[0]["city"] if not results.empty else None
    book_city = city_choice if city_choice != "Any city" else top_city

    st.link_button(
        "Book your room now",
        common.airbnb_search_url(book_city or "Europe", book_neighbourhood, room_types),
        disabled=book_city is None,
    )

    st.subheader(f"{len(results)} match{'es' if len(results) != 1 else ''}")

    if results.empty:
        st.info("No matches yet - try widening your budget or relaxing a filter.")
    else:
        display = results.rename(columns={
            "highlight": "Highlight",
            "city": "City",
            "neighbourhood": "Neighbourhood",
            "room_type": "Room type",
            "predicted_price": "Predicted price (EUR)",
            "listed_price": "Median listed price (EUR)",
            "listings": "Listings",
            "distance_km": "Distance from main landmark (km)",
        }).copy()
        display["Predicted price (EUR)"] = display["Predicted price (EUR)"].round(0)
        display["Median listed price (EUR)"] = display["Median listed price (EUR)"].round(0)
        display["Distance from main landmark (km)"] = display["Distance from main landmark (km)"].round(2)

        table_event = st.dataframe(
            display[["Highlight", "City", "Neighbourhood", "Room type", "Predicted price (EUR)",
                      "Median listed price (EUR)", "Listings", "Distance from main landmark (km)"]],
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="results_select",
        )

        selected_rows = table_event.selection.get("rows", []) if table_event.selection else []
        if selected_rows:
            picked = results.iloc[selected_rows[0]]
            picked_room_types = [picked["room_type"]] if picked["room_type"] in common.ROOM_TYPES else room_types
            picked_neighbourhood = None if picked["neighbourhood"] == "-" else picked["neighbourhood"]
            click_url = common.airbnb_search_url(picked["city"], picked_neighbourhood, picked_room_types)
            components.html(f'<script>window.open("{click_url}", "_blank")</script>', height=0)
            label = picked["city"] if picked_neighbourhood is None else f"{picked_neighbourhood}, {picked['city']}"
            st.link_button(f"Open Airbnb for {label}", click_url)
except Exception as e:
    st.error(f"Something went wrong building your results: {e}")
    if st.button("Back to Map"):
        st.switch_page("app.py")
