import copy
import urllib.parse

import pydeck as pdk
import streamlit as st
import streamlit.components.v1 as components

import common



def build_choropleth(listings_df, geojson, room_types, price_range):
    """Filter listings, compute per-neighbourhood medians, inject fill colors + tooltips into geojson."""
    filtered = listings_df[
        listings_df["room_type"].isin(room_types)
        & listings_df["price"].between(price_range[0], price_range[1])
    ]

    agg = filtered.groupby("neighbourhood")["price"].agg(["median", "count"])

    enriched = copy.deepcopy(geojson)

    if not agg.empty:
        cap = agg["median"].quantile(0.99)
        capped = agg["median"].clip(upper=cap)
        lo, hi = capped.min(), capped.max()
        span = hi - lo if hi > lo else 1.0
    else:
        cap, lo, hi, span = 0, 0, 1, 1

    for feature in enriched.get("features", []):
        name = feature.get("properties", {}).get("neighbourhood")
        if name in agg.index:
            median_price = float(agg.loc[name, "median"])
            count = int(agg.loc[name, "count"])
            capped_val = min(median_price, cap)
            norm = (capped_val - lo) / span
            color = common.interpolate_color(norm)
            tooltip_html = f"<b>{name}</b><br/>Median price: €{median_price:,.0f}<br/>Listings: {count}<br/><i>Click to open Airbnb</i>"
        else:
            median_price = 0
            count = 0
            color = [40, 40, 60, 60]
            tooltip_html = f"<b>{name}</b><br/>No listings in current filter"

        feature["properties"]["fill_color"] = color
        feature["properties"]["median_price"] = round(median_price, 1) if median_price else "N/A"
        feature["properties"]["count"] = count
        feature["properties"]["tooltip_html"] = tooltip_html

    stats = {
        "listings": len(filtered),
        "avg_price": filtered["price"].mean() if not filtered.empty else 0,
        "districts": filtered["neighbourhood"].nunique(),
    }

    return enriched, stats, filtered


st.set_page_config(page_title="StayCompass - Map", layout="wide", page_icon="static/logo.png")

font_scale, high_contrast, large_targets = common.render_appearance_controls()
common.inject_theme_css(font_scale, high_contrast, large_targets)

st.image("static/logo.png", width=220)
st.caption("Interactive price and density analytics across 16 European cities")

default_index = common.CITIES.index("Berlin")

filter_col1, filter_col2, filter_col3, filter_col4, filter_col5 = st.columns(5)
city = filter_col1.selectbox("City", common.CITIES, index=default_index)

listings = common.load_listings(city)
geojson = common.load_geojson(city)

room_types = filter_col2.multiselect("Room type", common.ROOM_TYPES, default=common.ROOM_TYPES)
if not room_types:
    st.warning("Select at least one room type.")
    room_types = common.ROOM_TYPES

all_neighbourhoods = sorted(listings["neighbourhood"].dropna().unique())
neighbourhood_choice = filter_col3.selectbox("Neighbourhood", ["Any neighbourhood"] + all_neighbourhoods)
book_neighbourhood = None if neighbourhood_choice == "Any neighbourhood" else neighbourhood_choice

price_min = float(listings["price"].min())
price_max = float(listings["price"].max())
p5 = float(listings["price"].quantile(0.05))
p95 = float(listings["price"].quantile(0.95))
if p5 >= p95:
    p95 = p5 + 1.0

min_input_key = f"min_input_{city}"
max_input_key = f"max_input_{city}"

if min_input_key not in st.session_state:
    st.session_state[min_input_key] = p5
if max_input_key not in st.session_state:
    st.session_state[max_input_key] = p95

# Clip into the current city's bounds before the widgets render, so switching
# to a city with a narrower price range never crashes a number_input.
st.session_state[min_input_key] = max(price_min, min(st.session_state[min_input_key], price_max))
st.session_state[max_input_key] = max(price_min, min(st.session_state[max_input_key], price_max))


def _clip_price_inputs():
    lo = max(price_min, min(st.session_state[min_input_key], price_max))
    hi = max(price_min, min(st.session_state[max_input_key], price_max))
    if lo > hi:
        lo, hi = hi, lo
    st.session_state[min_input_key] = lo
    st.session_state[max_input_key] = hi


price_box_col1, price_box_col2 = filter_col4.columns(2)
price_box_col1.number_input("Min €", min_value=price_min, max_value=price_max, step=1.0,
                             key=min_input_key, on_change=_clip_price_inputs)
price_box_col2.number_input("Max €", min_value=price_min, max_value=price_max, step=1.0,
                             key=max_input_key, on_change=_clip_price_inputs)

price_range = (st.session_state[min_input_key], st.session_state[max_input_key])
filter_col4.caption(f"€{price_range[0]:,.0f} - €{price_range[1]:,.0f}")

all_pois = common.POINTS_OF_INTEREST.get(city, [])
poi_names = [p["name"] for p in all_pois]
visible_poi_names = filter_col5.multiselect("Points of interest to show", poi_names, default=poi_names)

st.link_button(
    "Book on Airbnb",
    common.airbnb_search_url(city, book_neighbourhood, room_types),
)

st.sidebar.divider()
st.sidebar.subheader("Stats")

try:
    enriched_geo, stats, filtered_listings = build_choropleth(listings, geojson, room_types, price_range)

    st.sidebar.metric("Listings", f"{stats['listings']:,}")
    st.sidebar.metric("Avg. price", f"{stats['avg_price']:,.0f}")
    st.sidebar.metric("Districts", stats["districts"])

    choropleth_layer = pdk.Layer(
        "GeoJsonLayer",
        enriched_geo,
        id="choropleth",
        opacity=0.5,
        stroked=True,
        filled=True,
        get_fill_color="properties.fill_color",
        get_line_color=[80, 80, 80, 180],
        get_line_width=2,
        line_width_min_pixels=1,
        pickable=True,
        auto_highlight=True,
    )

    scatter_layer = pdk.Layer(
        "ScatterplotLayer",
        data=filtered_listings,
        get_position=["longitude", "latitude"],
        get_radius=30,
        radius_min_pixels=1,
        radius_max_pixels=3,
        get_fill_color=[255, 255, 255, 120],
        pickable=False,
    )

    city_landmarks = common.LANDMARKS[city]
    main_landmark_name = city_landmarks["landmark"]["name"]
    landmark_rows = [
        {
            "name": poi["name"],
            "lat": poi["lat"],
            "lon": poi["lon"],
            "color": [255, 100, 0, 255] if poi["name"] == main_landmark_name else [255, 215, 0, 240],
            "tooltip_html": f"<b>{poi['name']}</b>",
        }
        for poi in all_pois
        if poi["name"] in visible_poi_names
    ]

    landmark_layer = pdk.Layer(
        "ScatterplotLayer",
        id="landmarks",
        data=landmark_rows,
        get_position=["lon", "lat"],
        get_radius=160,
        radius_min_pixels=7,
        radius_max_pixels=14,
        get_fill_color="color",
        stroked=True,
        get_line_color=[30, 20, 0, 220],
        line_width_min_pixels=2,
        pickable=True,
    )

    tooltip = {
        "html": "{tooltip_html}",
        "style": {
            "backgroundColor": "#1a1a2e",
            "color": "white",
            "fontSize": "13px",
            "padding": "8px",
        },
    }

    view_state = pdk.ViewState(
        latitude=city_landmarks["landmark"]["lat"],
        longitude=city_landmarks["landmark"]["lon"],
        zoom=12,
        pitch=0,
    )

    deck = pdk.Deck(
        layers=[choropleth_layer, scatter_layer, landmark_layer],
        initial_view_state=view_state,
        tooltip=tooltip,
        map_style="dark",
    )

    map_event = st.pydeck_chart(
        deck,
        use_container_width=True,
        height=700,
        on_select="rerun",
        selection_mode="single-object",
        key="map_select",
    )

    clicked_objects = map_event.selection.get("objects", {}).get("choropleth", []) if map_event.selection else []
    if clicked_objects:
        clicked_feature = clicked_objects[0]
        clicked_neighbourhood = clicked_feature.get("properties", clicked_feature).get("neighbourhood")
        if clicked_neighbourhood:
            click_url = common.airbnb_search_url(city, clicked_neighbourhood, room_types)
            components.html(f'<script>window.open("{click_url}", "_blank")</script>', height=0)
            st.link_button(f"Open Airbnb for {clicked_neighbourhood}", click_url)

    clicked_landmarks = map_event.selection.get("objects", {}).get("landmarks", []) if map_event.selection else []
    if clicked_landmarks:
        lm_name = clicked_landmarks[0].get("name", "")
        if lm_name:
            maps_url = f"https://www.google.com/maps/search/?api=1&query={urllib.parse.quote(lm_name + ' ' + city)}"
            components.html(f'<script>window.open("{maps_url}", "_blank")</script>', height=0)
            st.link_button(f"Open Google Maps for {lm_name}", maps_url)
except Exception as e:
    st.error(f"Something went wrong loading this view: {e}")
    if st.button("Reset filters"):
        for key in (min_input_key, max_input_key):
            st.session_state.pop(key, None)
        st.rerun()
