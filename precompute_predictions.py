"""
Run once to pre-aggregate model predictions for all cities:
    python precompute_predictions.py

Results saved to model_artifacts/predictions/agg_{City}.pkl
App loads from these files instantly instead of running XGBoost on every restart.
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import common

OUT = pathlib.Path("model_artifacts/predictions")
OUT.mkdir(parents=True, exist_ok=True)

print(f"Precomputing predictions for {len(common.CITIES)} cities...\n")
total_groups = 0

for city in common.CITIES:
    out = OUT / f"agg_{city}.pkl"
    if out.exists():
        import pandas as pd
        existing = pd.read_pickle(out)
        print(f"[skip]  {city:<14} already cached ({len(existing)} groups, {out.stat().st_size // 1024} KB)")
        total_groups += len(existing)
        continue

    print(f"[...] {city}", end=" ", flush=True)
    df = common.load_listings(city).copy()
    df["predicted_price"] = common.predict_prices(city, df)
    lm = common.LANDMARKS[city]["landmark"]
    df["distance_km_landmark"] = common.haversine_km(
        df["latitude"], df["longitude"], lm["lat"], lm["lon"]
    )
    agg = df.groupby(["neighbourhood", "room_type"]).agg(
        predicted_price=("predicted_price", "median"),
        listed_price=("price", "median"),
        listings=("price", "count"),
        distance_km=("distance_km_landmark", "median"),
    ).reset_index()
    agg.to_pickle(out)
    total_groups += len(agg)
    print(f"done  ({len(agg)} groups, {out.stat().st_size // 1024} KB)")

print(f"\nDone. {total_groups} total groups across all cities.")
print("Restart the app - Trip Finder will now load instantly.")
