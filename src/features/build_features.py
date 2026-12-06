"""
Build feature matrix for PM2.5 next-day prediction per ADR-003.

Pipeline:
    1.  Filter PM2.5, dedup per (date, location_name), sort
    2.  Target: pm25 shifted -1 per station
    3.  Lag features: pm25 lag 1/2/3/7/14
    4.  Rolling features: mean 7/14/30/60d, std 7/14d, max 7d  ← shift(1) first to prevent leakage
    5.  Delta features: pm25_delta1, pm25_delta7  (rate of change)
    6.  Cyclical temporal: month sin/cos, DOW sin/cos
    7.  Season dummies (autumn = baseline, dropped)
    8.  Diwali features: diwali_countdown (days until), diwali_fallout (days after)
    9.  COVID lockdown flag
    10. Merge weather on (date, location_name)
    11. Derived weather: ventilation_coeff, is_stagnant
    12. Stubble burning seasonal features: stubble_wind, stubble_season
    13. Next-day weather features
    14. Industrial features per station (static, Haversine)
    15. Drop NaN rows (target + rolling warmup)
    16. Temporal split → train / val / test

Usage:
    python -m src.features.build_features

Input:
    data/cleaned/air_quality.parquet
    data/external/weather.parquet
    data/external/industrial.parquet

Output:
    data/features/train.parquet
    data/features/val.parquet
    data/features/test.parquet
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT         = Path(__file__).parents[2]
CLEANED_DIR  = ROOT / "data" / "cleaned"
EXTERNAL_DIR = ROOT / "data" / "external"
FEATURES_DIR = ROOT / "data" / "features"

TRAIN_END  = pd.Timestamp("2021-09-30")
VAL_END    = pd.Timestamp("2022-09-30")
TEST_START = pd.Timestamp("2025-02-01")  # skip dead zone Oct 2022–Jan 2025 (1–2 stations only)

# Diwali dates — tạo spike PM2.5 đột ngột không predict được từ weather thông thường
DIWALI_DATES = [
    pd.Timestamp("2022-10-24"),
    pd.Timestamp("2023-11-12"),
    pd.Timestamp("2024-11-01"),
    pd.Timestamp("2025-10-20"),
]

# India national lockdown — anomalously low PM2.5, not weather-driven
COVID_LOCKDOWN_START = pd.Timestamp("2020-03-24")
COVID_LOCKDOWN_END   = pd.Timestamp("2020-06-08")

WEATHER_COLS = [
    "temperature", "wind_speed", "wind_direction",
    "precipitation", "humidity", "et0", "blh",
]

# Explicit declaration — never derive feature list by column exclusion
FEATURE_COLS = [
    # Temporal — lag
    "pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_lag7", "pm25_lag14",
    # Temporal — rolling
    "pm25_roll7_mean", "pm25_roll14_mean", "pm25_roll30_mean", "pm25_roll60_mean",
    "pm25_roll7_std",  "pm25_roll14_std",
    "pm25_roll7_max",
    # Temporal — rate of change
    "pm25_delta1", "pm25_delta7",
    # Cyclical
    "month_sin", "month_cos", "dow_sin", "dow_cos",
    # Season dummies (autumn = baseline, excluded)
    "season_winter", "season_spring", "season_monsoon",
    # Diwali features (asymmetric: before vs after)
    "diwali_countdown", "diwali_fallout",
    # City-wide PM2.5 lag (captures Delhi background vs. local source)
    "city_pm25_lag1",
    # Weather
    "temperature", "wind_speed", "wind_direction",
    "precipitation", "humidity", "et0", "blh",
    # Derived weather
    "ventilation_coeff", "is_stagnant", "is_low_blh",
    # Industrial
    "dist_nearest_plant_km", "capacity_weighted_dist", "n_plants_50km",
    # Anomaly flag
    "covid_lockdown",
    # Next-day forecast weather (direct drivers of tomorrow's PM2.5)
    "wind_speed_nextday", "precipitation_nextday", "temperature_nextday",
    # Stubble burning seasonal features
    "stubble_wind", "stubble_season",
]

NEXT_DAY_WEATHER_COLS = ["wind_speed", "precipitation", "temperature"]

# ── Helpers ────────────────────────────────────────────────────────────────────

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    )
    return float(2 * R * np.arcsin(np.sqrt(a)))


def get_season(month: int) -> str:
    if month in [12, 1, 2]:    return "winter"
    if month in [3, 4, 5]:     return "spring"
    if month in [6, 7, 8, 9]:  return "monsoon"
    return "autumn"


def build_industrial_features(
    stations: pd.DataFrame,
    plants: pd.DataFrame,
) -> pd.DataFrame:
    records = []
    for _, st in stations.iterrows():
        dists = plants.apply(
            lambda p: haversine_km(
                st["latitude"], st["longitude"],
                p["latitude"], p["longitude"],
            ),
            axis=1,
        ).clip(lower=0.1)

        records.append({
            "location_name":         st["location_name"],
            "dist_nearest_plant_km": float(dists.min()),
            "capacity_weighted_dist": float((plants["capacity_mw"] / dists ** 2).sum()),
            "n_plants_50km":         int((dists <= 50).sum()),
        })
    return pd.DataFrame(records)


def _diwali_countdown(d: pd.Timestamp) -> int:
    """Days until the next Diwali, capped at 14 (no signal beyond 2 weeks)."""
    upcoming = [dw for dw in DIWALI_DATES if dw >= d]
    return min(int((min(upcoming) - d).days), 14) if upcoming else 14


def _diwali_fallout(d: pd.Timestamp) -> int:
    """Days since the last Diwali, capped at 7 (smoke clears within a week)."""
    past = [dw for dw in DIWALI_DATES if dw <= d]
    return min(int((d - max(past)).days), 7) if past else 7


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────────
    logger.info("Loading cleaned data...")
    aq      = pd.read_parquet(CLEANED_DIR / "air_quality.parquet")
    weather = pd.read_parquet(EXTERNAL_DIR / "weather.parquet")
    plants  = pd.read_parquet(EXTERNAL_DIR / "industrial.parquet")

    # ── Step 1: PM2.5, dedup per (date, location_name), sort ─────────────────
    df = (
        aq[aq["parameter"] == "pm25"]
        [["date", "location_name", "latitude", "longitude", "value"]]
        .rename(columns={"value": "pm25"})
        .copy()
    )
    df["date"] = pd.to_datetime(df["date"])

    n_before = len(df)
    df = (
        df.groupby(["date", "location_name"], as_index=False)
        .agg(pm25=("pm25", "mean"), latitude=("latitude", "first"), longitude=("longitude", "first"))
    )
    if len(df) < n_before:
        logger.info(f"Deduped {n_before - len(df)} duplicate (date, location_name) pm25 rows")

    df = df.sort_values(["location_name", "date"]).reset_index(drop=True)
    logger.info(f"PM2.5 rows: {len(df):,}  stations: {df['location_name'].nunique()}")

    # ── Step 2: Target ────────────────────────────────────────────────────────
    df["pm25_target"] = df.groupby("location_name")["pm25"].shift(-1)

    # ── Step 3: Lag features ──────────────────────────────────────────────────
    for lag in [1, 2, 3, 7, 14]:
        df[f"pm25_lag{lag}"] = df.groupby("location_name")["pm25"].shift(lag)

    # ── Step 3.5: City-wide PM2.5 lag ────────────────────────────────────────
    # Phân biệt: "toàn thành phố ô nhiễm hôm qua" vs "chỉ trạm này ô nhiễm".
    # Computed TRƯỚC rolling để không leakage (dùng raw pm25, không shift trước).
    city_pm25_daily = df.groupby("date")["pm25"].mean().sort_index()
    city_lag_df = pd.DataFrame({
        "date":           city_pm25_daily.index,
        "city_pm25_lag1": city_pm25_daily.shift(1).values,
    })
    df = df.merge(city_lag_df, on="date", how="left")
    logger.info("City-wide PM2.5 lag computed (city_pm25_lag1)")

    # ── Step 4: Rolling features (shift BEFORE rolling → no leakage) ──────────
    grp = df.groupby("location_name")["pm25"]

    for window in [7, 14, 30, 60]:
        df[f"pm25_roll{window}_mean"] = grp.transform(
            lambda x, w=window: x.shift(1).rolling(w, min_periods=w // 2).mean()
        )
    for window in [7, 14]:
        df[f"pm25_roll{window}_std"] = grp.transform(
            lambda x, w=window: x.shift(1).rolling(w, min_periods=w // 2).std()
        )
    df["pm25_roll7_max"] = grp.transform(
        lambda x: x.shift(1).rolling(7, min_periods=4).max()
    )
    logger.info("Rolling features computed (mean/std/max)")

    # ── Step 5: Delta features (rate of change) ───────────────────────────────
    # pm25_delta1 = today − yesterday: signals whether pollution is rising or falling
    df["pm25_delta1"] = df["pm25"] - df["pm25_lag1"]
    df["pm25_delta7"] = df["pm25"] - df["pm25_lag7"]
    logger.info("Delta features computed (delta1, delta7)")

    # ── Step 6: Cyclical temporal ─────────────────────────────────────────────
    df["month_sin"] = np.sin(2 * np.pi * df["date"].dt.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["date"].dt.month / 12)
    df["dow_sin"]   = np.sin(2 * np.pi * df["date"].dt.dayofweek / 7)
    df["dow_cos"]   = np.cos(2 * np.pi * df["date"].dt.dayofweek / 7)

    # ── Step 7: Season dummies (autumn = baseline) ────────────────────────────
    df["season_winter"]  = df["date"].dt.month.map(get_season) == "winter"
    df["season_spring"]  = df["date"].dt.month.map(get_season) == "spring"
    df["season_monsoon"] = df["date"].dt.month.map(get_season) == "monsoon"

    # ── Step 8: Diwali features (asymmetric) ──────────────────────────────────
    # countdown: 0–14 days before Diwali (peak effect on the day itself)
    # fallout:   0–7  days after  Diwali (smoke lingers 3–5 days post-event)
    df["diwali_countdown"] = df["date"].apply(_diwali_countdown)
    df["diwali_fallout"]   = df["date"].apply(_diwali_fallout)
    logger.info("Diwali features computed (countdown, fallout)")

    # ── Step 9: COVID lockdown flag ───────────────────────────────────────────
    df["covid_lockdown"] = (
        (df["date"] >= COVID_LOCKDOWN_START) & (df["date"] <= COVID_LOCKDOWN_END)
    ).astype(int)
    logger.info(f"COVID lockdown: {df['covid_lockdown'].sum()} rows flagged")

    # ── Step 10: Merge weather ────────────────────────────────────────────────
    weather["date"] = pd.to_datetime(weather["date"])
    df = df.merge(
        weather[["date", "location_name"] + WEATHER_COLS],
        on=["date", "location_name"],
        how="left",
    )
    n_missing = df["temperature"].isna().sum()
    logger.info(
        f"Weather merge: {len(df) - n_missing:,} matched, "
        f"{n_missing} unmatched ({n_missing / len(df) * 100:.1f}%)"
    )

    # ── Step 11: Derived weather features ────────────────────────────────────
    # ventilation_coeff: low value = poor air dispersion (cold + low wind)
    # Inversions are most severe when both temperature and wind speed are low.
    df["ventilation_coeff"] = df["wind_speed"] * (df["temperature"] + 15).clip(lower=1)
    # is_stagnant: binary flag for extreme stagnation conditions
    df["is_stagnant"] = (
        (df["wind_speed"] < 10) & (df["temperature"] < 15)
    ).astype(int)
    # BLH < 500m: Planetary Boundary Layer collapse → pollution trapped near surface
    df["is_low_blh"] = (df["blh"] < 500).astype(int)
    logger.info("Derived weather features computed (ventilation_coeff, is_stagnant, is_low_blh)")

    # ── Step 12: Stubble burning features ────────────────────────────────────
    # Punjab/Haryana crop residue burning (Oct–Nov) blows into Delhi via NW winds.
    # stubble_wind:   NW wind (270–360°) during burning season = active smoke corridor
    # stubble_season: smooth bell curve peaking Oct 27 (DOY 300), ±45 days window
    df["stubble_wind"] = (
        (df["date"].dt.month.isin([10, 11])) &
        (df["wind_direction"] >= 270)
    ).astype(int)
    df["stubble_season"] = df["date"].apply(
        lambda d: max(0.0, 1.0 - abs((d.dayofyear - 300) / 45))
        if d.month in [10, 11] else 0.0
    )
    logger.info("Stubble burning features computed (stubble_wind, stubble_season)")

    # ── Step 13: Next-day weather features ───────────────────────────────────
    for col in NEXT_DAY_WEATHER_COLS:
        df[f"{col}_nextday"] = df.groupby("location_name")[col].shift(-1)
    logger.info(f"Next-day weather: {', '.join(f'{c}_nextday' for c in NEXT_DAY_WEATHER_COLS)}")

    # ── Step 14: Industrial features (static per station) ────────────────────
    stations = df[["location_name", "latitude", "longitude"]].drop_duplicates("location_name")
    ind_feats = build_industrial_features(stations, plants)
    df = df.merge(ind_feats, on="location_name", how="left")
    logger.info(
        f"Industrial: dist_nearest min={ind_feats['dist_nearest_plant_km'].min():.1f}km "
        f"max={ind_feats['dist_nearest_plant_km'].max():.1f}km"
    )

    # ── Step 15: Drop NaN rows ────────────────────────────────────────────────
    before = len(df)
    df = df.dropna(subset=["pm25_target"])
    logger.info(f"Dropped {before - len(df)} rows: NaN target (last day per station)")

    before = len(df)
    df = df.dropna(subset=FEATURE_COLS)
    logger.info(f"Dropped {before - len(df)} rows: NaN features (rolling warmup / weather)")

    logger.info(f"Features ({len(FEATURE_COLS)}): {FEATURE_COLS}")
    logger.info(f"Final dataset: {len(df):,} rows")

    # ── Step 16: Temporal split ───────────────────────────────────────────────
    train = df[df["date"] <= TRAIN_END].copy()
    val   = df[(df["date"] > TRAIN_END) & (df["date"] <= VAL_END)].copy()
    test  = df[df["date"] >= TEST_START].copy()

    for name, split in [("Train", train), ("Val", val), ("Test", test)]:
        if split.empty:
            logger.warning(f"{name:5s}: 0 rows — check TRAIN_END/VAL_END constants")
        else:
            logger.info(
                f"{name:5s}: {len(split):,} rows  "
                f"{split['date'].min().date()} -> {split['date'].max().date()}"
            )

    # ── Save ──────────────────────────────────────────────────────────────────
    train.to_parquet(FEATURES_DIR / "train.parquet", index=False)
    val.to_parquet(FEATURES_DIR / "val.parquet", index=False)
    test.to_parquet(FEATURES_DIR / "test.parquet", index=False)
    logger.info("Saved train/val/test.parquet -> data/features/")


if __name__ == "__main__":
    main()
