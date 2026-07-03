import json
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

DATA_DIR = Path(__file__).parent

CITIES = [
    "Amsterdam", "Athens", "Berlin", "Brussels", "Budapest", "Copenhagen",
    "Dublin", "Lisbon", "London", "Madrid", "Oslo", "Prague", "Riga",
    "Rome", "Stockholm", "Vienna",
]

ROOM_TYPES = ["Entire home/apt", "Private room", "Shared room", "Hotel room"]

# Average annual EUR exchange rate for 2025 (local currency units per 1 EUR).
# Source: ECB / X-Rates annual averages (same rates used to train the price models
# in EDA.ipynb). Cities not listed already report their price in EUR (rate = 1.0).
# IMPORTANT: the XGBoost models were trained on price_eur = price / rate, so
# load_listings() applies this same conversion to keep listed vs predicted prices
# on the same (EUR) scale.
CURRENCY_RATES = {
    "London": 0.8571,      # GBP
    "Oslo": 11.723,        # NOK
    "Stockholm": 11.065,   # SEK
    "Copenhagen": 7.4645,  # DKK
    "Budapest": 397.81,    # HUF
    "Prague": 24.691,      # CZK
}

LANDMARKS = {
    "London": {"landmark": {"name": "Trafalgar Square", "lat": 51.5080, "lon": -0.1281},
               "hub": {"name": "Canary Wharf", "lat": 51.5054, "lon": -0.0235}},
    "Rome": {"landmark": {"name": "Colosseum", "lat": 41.8902, "lon": 12.4922},
             "hub": {"name": "Vatican", "lat": 41.9022, "lon": 12.4539}},
    "Madrid": {"landmark": {"name": "Puerta del Sol", "lat": 40.4168, "lon": -3.7038},
               "hub": {"name": "Atocha Station", "lat": 40.4063, "lon": -3.6919}},
    "Berlin": {"landmark": {"name": "Brandenburg Gate", "lat": 52.5163, "lon": 13.3777},
               "hub": {"name": "Alexanderplatz", "lat": 52.5219, "lon": 13.4132}},
    "Amsterdam": {"landmark": {"name": "Dam Square", "lat": 52.3730, "lon": 4.8932},
                  "hub": {"name": "Zuidas", "lat": 52.3380, "lon": 4.8725}},
    "Brussels": {"landmark": {"name": "Grand Place", "lat": 50.8467, "lon": 4.3525},
                 "hub": {"name": "EU Quarter", "lat": 50.8436, "lon": 4.3800}},
    "Dublin": {"landmark": {"name": "O'Connell Bridge", "lat": 53.3472, "lon": -6.2592},
               "hub": {"name": "Docklands", "lat": 53.3478, "lon": -6.2419}},
    "Vienna": {"landmark": {"name": "Stephansdom", "lat": 48.2082, "lon": 16.3738},
               "hub": {"name": "Donau City", "lat": 48.2350, "lon": 16.4110}},
    "Prague": {"landmark": {"name": "Old Town Square", "lat": 50.0875, "lon": 14.4213},
               "hub": {"name": "Zizkov", "lat": 50.0830, "lon": 14.4490}},
    "Budapest": {"landmark": {"name": "Chain Bridge", "lat": 47.4983, "lon": 19.0408},
                 "hub": {"name": "Buda Castle", "lat": 47.4961, "lon": 19.0398}},
    "Lisbon": {"landmark": {"name": "Praca do Comercio", "lat": 38.7075, "lon": -9.1364},
               "hub": {"name": "Parque das Nacoes", "lat": 38.7686, "lon": -9.0937}},
    "Athens": {"landmark": {"name": "Syntagma Square", "lat": 37.9755, "lon": 23.7348},
               "hub": {"name": "Piraeus Port", "lat": 37.9483, "lon": 23.6429}},
    "Copenhagen": {"landmark": {"name": "City Hall Square", "lat": 55.6761, "lon": 12.5683},
                   "hub": {"name": "Norrebro", "lat": 55.6929, "lon": 12.5500}},
    "Stockholm": {"landmark": {"name": "Gamla Stan", "lat": 59.3258, "lon": 18.0716},
                  "hub": {"name": "Kista", "lat": 59.4034, "lon": 17.9445}},
    "Oslo": {"landmark": {"name": "Oslo Cathedral", "lat": 59.9127, "lon": 10.7461},
             "hub": {"name": "Majorstuen", "lat": 59.9296, "lon": 10.7152}},
    "Riga": {"landmark": {"name": "Old Town center", "lat": 56.9496, "lon": 24.1052},
             "hub": {"name": "Agenskalns", "lat": 56.9304, "lon": 24.0856}},
}

LANDMARK_ICONS = {
    "London": {"landmark": "⛲", "hub": "🏙️"},
    "Rome": {"landmark": "🏛️", "hub": "⛪"},
    "Madrid": {"landmark": "📍", "hub": "🚉"},
    "Berlin": {"landmark": "🚪", "hub": "🗼"},
    "Amsterdam": {"landmark": "📍", "hub": "🏢"},
    "Brussels": {"landmark": "🏛️", "hub": "🏢"},
    "Dublin": {"landmark": "🌉", "hub": "🏢"},
    "Vienna": {"landmark": "⛪", "hub": "🏢"},
    "Prague": {"landmark": "📍", "hub": "🗼"},
    "Budapest": {"landmark": "🌉", "hub": "🏰"},
    "Lisbon": {"landmark": "📍", "hub": "🎡"},
    "Athens": {"landmark": "📍", "hub": "⚓"},
    "Copenhagen": {"landmark": "🏛️", "hub": "🏘️"},
    "Stockholm": {"landmark": "🏘️", "hub": "🏢"},
    "Oslo": {"landmark": "⛪", "hub": "🏘️"},
    "Riga": {"landmark": "🏘️", "hub": "🏘️"},
}

def _load_points_of_interest() -> dict:
    """Parse the POI table from landmark.md into {city: [{name, lat, lon}, ...]}."""
    md_path = DATA_DIR / "landmark.md"
    result: dict[str, list] = {}
    in_poi_table = False
    with open(md_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("| City | Name | Lat | Lon |"):
                in_poi_table = True
                continue
            if in_poi_table:
                if not line.startswith("|") or line.startswith("|---"):
                    continue
                parts = [p.strip() for p in line.strip("|").split("|")]
                if len(parts) < 4:
                    continue
                city, name, lat_s, lon_s = parts[0], parts[1], parts[2], parts[3]
                try:
                    result.setdefault(city, []).append(
                        {"name": name, "lat": float(lat_s), "lon": float(lon_s)}
                    )
                except ValueError:
                    pass
    return result


POINTS_OF_INTEREST = _load_points_of_interest()

# --- kept for backward compat reference (not used by POI display) ---
_POI_COMPAT = {
    "London": [
        {"name": "Trafalgar Square", "lat": 51.5080, "lon": -0.1281},
        {"name": "Canary Wharf", "lat": 51.5054, "lon": -0.0235},
        {"name": "Tower Bridge", "lat": 51.5055, "lon": -0.0754},
        {"name": "British Museum", "lat": 51.5194, "lon": -0.1270},
        {"name": "Buckingham Palace", "lat": 51.5014, "lon": -0.1419},
        {"name": "The Shard", "lat": 51.5045, "lon": -0.0865},
        {"name": "Hyde Park", "lat": 51.5073, "lon": -0.1657},
        {"name": "St Paul's Cathedral", "lat": 51.5138, "lon": -0.0984},
        {"name": "Westminster Abbey", "lat": 51.4994, "lon": -0.1273},
        {"name": "Camden Market", "lat": 51.5414, "lon": -0.1465},
    ],
    "Rome": [
        {"name": "Colosseum", "lat": 41.8902, "lon": 12.4922},
        {"name": "Vatican / St. Peter's Square", "lat": 41.9022, "lon": 12.4539},
        {"name": "Trevi Fountain", "lat": 41.9009, "lon": 12.4833},
        {"name": "Pantheon", "lat": 41.8986, "lon": 12.4769},
        {"name": "Spanish Steps", "lat": 41.9059, "lon": 12.4823},
        {"name": "Piazza Navona", "lat": 41.8992, "lon": 12.4731},
        {"name": "Trastevere", "lat": 41.8896, "lon": 12.4694},
        {"name": "Borghese Gallery", "lat": 41.9142, "lon": 12.4922},
    ],
    "Madrid": [
        {"name": "Puerta del Sol", "lat": 40.4168, "lon": -3.7038},
        {"name": "Atocha Station", "lat": 40.4063, "lon": -3.6919},
        {"name": "Royal Palace", "lat": 40.4180, "lon": -3.7144},
        {"name": "Prado Museum", "lat": 40.4138, "lon": -3.6921},
        {"name": "Retiro Park", "lat": 40.4153, "lon": -3.6844},
        {"name": "Plaza Mayor", "lat": 40.4154, "lon": -3.7074},
        {"name": "Gran Via", "lat": 40.4200, "lon": -3.7038},
        {"name": "Santiago Bernabeu", "lat": 40.4531, "lon": -3.6883},
    ],
    "Berlin": [
        {"name": "Brandenburg Gate", "lat": 52.5163, "lon": 13.3777},
        {"name": "Alexanderplatz", "lat": 52.5219, "lon": 13.4132},
        {"name": "Reichstag", "lat": 52.5186, "lon": 13.3762},
        {"name": "Museum Island", "lat": 52.5169, "lon": 13.4016},
        {"name": "East Side Gallery", "lat": 52.5050, "lon": 13.4396},
        {"name": "Checkpoint Charlie", "lat": 52.5076, "lon": 13.3904},
        {"name": "Tiergarten", "lat": 52.5145, "lon": 13.3501},
        {"name": "Potsdamer Platz", "lat": 52.5096, "lon": 13.3759},
    ],
    "Amsterdam": [
        {"name": "Dam Square", "lat": 52.3730, "lon": 4.8932},
        {"name": "Zuidas", "lat": 52.3380, "lon": 4.8725},
        {"name": "Anne Frank House", "lat": 52.3752, "lon": 4.8840},
        {"name": "Rijksmuseum", "lat": 52.3600, "lon": 4.8852},
        {"name": "Vondelpark", "lat": 52.3580, "lon": 4.8686},
        {"name": "Van Gogh Museum", "lat": 52.3584, "lon": 4.8811},
        {"name": "Jordaan", "lat": 52.3746, "lon": 4.8800},
        {"name": "Royal Palace Amsterdam", "lat": 52.3731, "lon": 4.8913},
    ],
    "Brussels": [
        {"name": "Grand Place", "lat": 50.8467, "lon": 4.3525},
        {"name": "EU Quarter", "lat": 50.8436, "lon": 4.3800},
        {"name": "Atomium", "lat": 50.8949, "lon": 4.3414},
        {"name": "Manneken Pis", "lat": 50.8450, "lon": 4.3500},
        {"name": "Royal Palace of Brussels", "lat": 50.8429, "lon": 4.3655},
        {"name": "Cinquantenaire Park", "lat": 50.8410, "lon": 4.3917},
        {"name": "Sablon", "lat": 50.8408, "lon": 4.3555},
        {"name": "Mont des Arts", "lat": 50.8443, "lon": 4.3576},
    ],
    "Dublin": [
        {"name": "O'Connell Bridge", "lat": 53.3472, "lon": -6.2592},
        {"name": "Docklands", "lat": 53.3478, "lon": -6.2419},
        {"name": "Trinity College", "lat": 53.3438, "lon": -6.2546},
        {"name": "Guinness Storehouse", "lat": 53.3419, "lon": -6.2867},
        {"name": "Temple Bar", "lat": 53.3454, "lon": -6.2637},
        {"name": "St Stephen's Green", "lat": 53.3382, "lon": -6.2592},
        {"name": "Dublin Castle", "lat": 53.3429, "lon": -6.2674},
        {"name": "Phoenix Park", "lat": 53.3556, "lon": -6.3298},
    ],
    "Vienna": [
        {"name": "Stephansdom", "lat": 48.2082, "lon": 16.3738},
        {"name": "Donau City", "lat": 48.2350, "lon": 16.4110},
        {"name": "Schonbrunn Palace", "lat": 48.1847, "lon": 16.3122},
        {"name": "Belvedere Palace", "lat": 48.1916, "lon": 16.3805},
        {"name": "Hofburg Palace", "lat": 48.2065, "lon": 16.3658},
        {"name": "Prater", "lat": 48.2167, "lon": 16.3990},
        {"name": "Naschmarkt", "lat": 48.1990, "lon": 16.3652},
        {"name": "MuseumsQuartier", "lat": 48.2032, "lon": 16.3593},
    ],
    "Prague": [
        {"name": "Old Town Square", "lat": 50.0875, "lon": 14.4213},
        {"name": "Zizkov", "lat": 50.0830, "lon": 14.4490},
        {"name": "Charles Bridge", "lat": 50.0865, "lon": 14.4114},
        {"name": "Prague Castle", "lat": 50.0909, "lon": 14.4006},
        {"name": "Wenceslas Square", "lat": 50.0810, "lon": 14.4280},
        {"name": "Petrin Hill", "lat": 50.0837, "lon": 14.3947},
        {"name": "Vysehrad", "lat": 50.0653, "lon": 14.4189},
        {"name": "Jewish Quarter", "lat": 50.0911, "lon": 14.4191},
    ],
    "Budapest": [
        {"name": "Chain Bridge", "lat": 47.4983, "lon": 19.0408},
        {"name": "Buda Castle", "lat": 47.4961, "lon": 19.0398},
        {"name": "Parliament Building", "lat": 47.5070, "lon": 19.0458},
        {"name": "Fisherman's Bastion", "lat": 47.5022, "lon": 19.0347},
        {"name": "Heroes Square", "lat": 47.5145, "lon": 19.0775},
        {"name": "Gellert Hill", "lat": 47.4858, "lon": 19.0457},
        {"name": "Margaret Island", "lat": 47.5283, "lon": 19.0467},
        {"name": "Great Market Hall", "lat": 47.4863, "lon": 19.0598},
    ],
    "Lisbon": [
        {"name": "Praca do Comercio", "lat": 38.7075, "lon": -9.1364},
        {"name": "Parque das Nacoes", "lat": 38.7686, "lon": -9.0937},
        {"name": "Belem Tower", "lat": 38.6916, "lon": -9.2160},
        {"name": "Jeronimos Monastery", "lat": 38.6979, "lon": -9.2065},
        {"name": "Alfama", "lat": 38.7128, "lon": -9.1303},
        {"name": "Sao Jorge Castle", "lat": 38.7139, "lon": -9.1335},
        {"name": "Bairro Alto", "lat": 38.7122, "lon": -9.1456},
        {"name": "LX Factory", "lat": 38.7028, "lon": -9.1779},
    ],
    "Athens": [
        {"name": "Syntagma Square", "lat": 37.9755, "lon": 23.7348},
        {"name": "Piraeus Port", "lat": 37.9483, "lon": 23.6429},
        {"name": "Acropolis", "lat": 37.9715, "lon": 23.7257},
        {"name": "Plaka", "lat": 37.9722, "lon": 23.7295},
        {"name": "Ancient Agora", "lat": 37.9748, "lon": 23.7224},
        {"name": "Lycabettus Hill", "lat": 37.9779, "lon": 23.7444},
        {"name": "Monastiraki", "lat": 37.9759, "lon": 23.7257},
        {"name": "National Garden", "lat": 37.9728, "lon": 23.7372},
    ],
    "Copenhagen": [
        {"name": "City Hall Square", "lat": 55.6761, "lon": 12.5683},
        {"name": "Norrebro", "lat": 55.6929, "lon": 12.5500},
        {"name": "Nyhavn", "lat": 55.6797, "lon": 12.5910},
        {"name": "Tivoli Gardens", "lat": 55.6736, "lon": 12.5681},
        {"name": "The Little Mermaid", "lat": 55.6929, "lon": 12.5993},
        {"name": "Christiania", "lat": 55.6740, "lon": 12.5986},
        {"name": "Rosenborg Castle", "lat": 55.6857, "lon": 12.5775},
        {"name": "Amalienborg", "lat": 55.6840, "lon": 12.5934},
    ],
    "Stockholm": [
        {"name": "Gamla Stan", "lat": 59.3258, "lon": 18.0716},
        {"name": "Kista", "lat": 59.4034, "lon": 17.9445},
        {"name": "Vasa Museum", "lat": 59.3280, "lon": 18.0914},
        {"name": "Skansen", "lat": 59.3258, "lon": 18.1028},
        {"name": "Drottningholm Palace", "lat": 59.3226, "lon": 17.8869},
        {"name": "Sodermalm", "lat": 59.3151, "lon": 18.0710},
        {"name": "Djurgarden", "lat": 59.3252, "lon": 18.1136},
        {"name": "Stockholm City Hall", "lat": 59.3274, "lon": 18.0540},
    ],
    "Oslo": [
        {"name": "Oslo Cathedral", "lat": 59.9127, "lon": 10.7461},
        {"name": "Majorstuen", "lat": 59.9296, "lon": 10.7152},
        {"name": "Vigeland Park", "lat": 59.9270, "lon": 10.7003},
        {"name": "Akershus Fortress", "lat": 59.9075, "lon": 10.7372},
        {"name": "Oslo Opera House", "lat": 59.9075, "lon": 10.7530},
        {"name": "Holmenkollen", "lat": 59.9633, "lon": 10.6664},
        {"name": "Aker Brygge", "lat": 59.9106, "lon": 10.7290},
        {"name": "Munch Museum", "lat": 59.9061, "lon": 10.7564},
    ],
    "Riga": [
        {"name": "Old Town center", "lat": 56.9496, "lon": 24.1052},
        {"name": "Agenskalns", "lat": 56.9304, "lon": 24.0856},
        {"name": "House of the Blackheads", "lat": 56.9479, "lon": 24.1067},
        {"name": "Riga Central Market", "lat": 56.9460, "lon": 24.1064},
        {"name": "Art Nouveau District", "lat": 56.9580, "lon": 24.1130},
        {"name": "Riga Cathedral", "lat": 56.9489, "lon": 24.1037},
        {"name": "Freedom Monument", "lat": 56.9517, "lon": 24.1133},
        {"name": "Bastion Hill", "lat": 56.9500, "lon": 24.1110},
    ],
}

COLOR_STOPS = [
    (0.0, (255, 255, 200)),
    (0.33, (255, 200, 80)),
    (0.66, (240, 100, 40)),
    (1.0, (180, 20, 20)),
]


def interpolate_color(value: float) -> list:
    """4-stop yellow-to-dark-red interpolation for choropleth fill."""
    value = max(0.0, min(1.0, value))
    for i in range(len(COLOR_STOPS) - 1):
        v0, c0 = COLOR_STOPS[i]
        v1, c1 = COLOR_STOPS[i + 1]
        if v0 <= value <= v1:
            t = 0 if v1 == v0 else (value - v0) / (v1 - v0)
            r = round(c0[0] + (c1[0] - c0[0]) * t)
            g = round(c0[1] + (c1[1] - c0[1]) * t)
            b = round(c0[2] + (c1[2] - c0[2]) * t)
            return [r, g, b, 140]
    return [180, 20, 20, 140]


@st.cache_data
def load_listings(city: str) -> pd.DataFrame:
    path = DATA_DIR / city / f"listings_{city}.csv"
    df = pd.read_csv(path, encoding="utf-8")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price", "latitude", "longitude"])
    df = df[df["price"] > 0]
    # Convert local-currency price to EUR so it matches the model's EUR predictions.
    # Non-Eurozone cities (London/Oslo/Stockholm/Copenhagen/Budapest/Prague) quote
    # price in local currency; every other city already reports EUR (rate = 1.0).
    df["price"] = df["price"] / CURRENCY_RATES.get(city, 1.0)
    return df


@st.cache_data
def load_geojson(city: str) -> dict:
    path = DATA_DIR / city / f"neighbourhoods_{city}.geojson"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_feature_columns() -> dict:
    path = DATA_DIR / "model_artifacts" / "feature_columns.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_booster(city: str) -> xgb.Booster:
    path = DATA_DIR / "model_artifacts" / "by_city" / f"xgb_price_model_{city}.json"
    booster = xgb.Booster()
    booster.load_model(str(path))
    return booster


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(v) for v in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def predict_prices(city: str, df: pd.DataFrame) -> np.ndarray:
    """Predict price (EUR) per row using the city's trained XGBoost model."""
    meta = load_feature_columns()[city]
    booster = load_booster(city)
    feature_cols = meta["feature_cols"]
    categorical_cols = meta["categorical_cols"]
    category_levels = meta["category_levels"]
    landmark = LANDMARKS[city]["landmark"]
    hub = LANDMARKS[city]["hub"]

    X = pd.DataFrame(index=df.index)
    if "distance_km_landmark" in feature_cols:
        X["distance_km_landmark"] = haversine_km(df["latitude"], df["longitude"], landmark["lat"], landmark["lon"])
    if "distance_km_hub" in feature_cols:
        X["distance_km_hub"] = haversine_km(df["latitude"], df["longitude"], hub["lat"], hub["lon"])
    if "availability_365" in feature_cols:
        X["availability_365"] = df["availability_365"].fillna(df["availability_365"].median())
    if "neighbourhood" in feature_cols:
        X["neighbourhood"] = df["neighbourhood"]
    if "room_type" in feature_cols:
        X["room_type"] = df["room_type"]
    if "host_multi_listing" in feature_cols:
        listings_count = df.get("calculated_host_listings_count", pd.Series(1, index=df.index)).fillna(1)
        X["host_multi_listing"] = np.where(listings_count > 1, "yes", "no")

    X = X[feature_cols]
    for col in categorical_cols:
        X[col] = pd.Categorical(X[col], categories=category_levels[col])

    dmatrix = xgb.DMatrix(X, enable_categorical=True)
    log_pred = booster.predict(dmatrix)
    return np.expm1(log_pred)


PREDICTIONS_DIR = DATA_DIR / "model_artifacts" / "predictions"


@st.cache_data
def load_city_agg(city: str) -> pd.DataFrame:
    """Return pre-aggregated (neighbourhood × room_type) predictions for a city.

    Columns: neighbourhood, room_type, predicted_price, listed_price, listings, distance_km.
    Loads from disk cache if available; falls back to live model inference and saves result.
    """
    cache_file = PREDICTIONS_DIR / f"agg_{city}.pkl"
    if cache_file.exists():
        try:
            return pd.read_pickle(cache_file)
        except Exception:
            pass  # corrupt file → recompute
    # Fallback: run model live
    df = load_listings(city).copy()
    df["predicted_price"] = predict_prices(city, df)
    lm = LANDMARKS[city]["landmark"]
    df["distance_km_landmark"] = haversine_km(
        df["latitude"], df["longitude"], lm["lat"], lm["lon"]
    )
    agg = df.groupby(["neighbourhood", "room_type"]).agg(
        predicted_price=("predicted_price", "median"),
        listed_price=("price", "median"),
        listings=("price", "count"),
        distance_km=("distance_km_landmark", "median"),
    ).reset_index()
    try:
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        agg.to_pickle(cache_file)
    except Exception:
        pass
    return agg


def airbnb_search_url(city: str, neighbourhood: str | None = None, room_types: list | None = None) -> str:
    location = f"{city}--{neighbourhood}" if neighbourhood else city
    base = f"https://www.airbnb.com/s/{urllib.parse.quote(location)}/homes"
    if room_types:
        params = "&".join(f"room_types%5B%5D={urllib.parse.quote(rt)}" for rt in room_types)
        return f"{base}?{params}"
    return base


def render_appearance_controls():
    with st.sidebar.expander("Appearance & accessibility", expanded=False):
        font_scale = st.slider("Font size", 0.8, 1.6, 1.0, 0.1, key="font_scale")
        high_contrast = st.checkbox("High contrast mode", value=False, key="high_contrast")
        large_targets = st.checkbox("Larger buttons & controls", value=False, key="large_targets")
    return font_scale, high_contrast, large_targets


def inject_theme_css(font_scale: float = 1.0, high_contrast: bool = False, large_targets: bool = False):
    bg, sidebar_bg, text = "#0e1117", "#161925", "#f0f0f0"

    if high_contrast:
        text = "#ffffff"
        accent = "#ffcc00"
    else:
        accent = "#ff5a5f"

    control_padding = "0.9rem" if large_targets else "0.5rem"

    st.markdown(
        f"""
        <style>
        html {{ font-size: {font_scale * 100:.0f}%; }}
        .main {{ background-color: {bg}; }}
        section[data-testid="stSidebar"] {{ background-color: {sidebar_bg}; }}
        h1, h2, h3 {{ color: {text}; }}
        .stButton button, .stLinkButton a {{
            padding: {control_padding} !important;
            border: 2px solid {accent} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
