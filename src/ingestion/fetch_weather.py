"""
Fetch historical weather data from Open-Meteo ERA5 (free, no API key).

Usage:
    python -m src.ingestion.fetch_weather

Requires:
    data/.cache/delhi_locations.json  (run fetch_air_quality.py first)

Output:
    data/external/weather.parquet
    data/raw/weather_chunks/<lat>_<lon>/<start>_<end>.parquet  (resumable cache)

Requests are split per ERA5 grid cell (0.25°) and per calendar year, so
stations sharing a cell are fetched once and a run interrupted by the
Open-Meteo daily quota resumes where it stopped.

Columns: date, location_name, latitude, longitude,
         temperature, wind_speed, wind_direction, precipitation,
         humidity, et0, blh
"""

import json
import logging
import sys
import time
from pathlib import Path

import openmeteo_requests
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parents[2]
CACHE_DIR = ROOT / "data" / ".cache"
EXTERNAL_DIR = ROOT / "data" / "external"
DATE_FROM = "2018-01-01"
DATE_TO = "2025-12-31"

OM_URL = "https://archive-api.open-meteo.com/v1/era5"
CHUNK_DIR = ROOT / "data" / "raw" / "weather_chunks"  # resumable per-cell/year cache
GRID_DEG = 0.25         # ERA5 resolution
REQUEST_SLEEP_S = 2.0   # pause between chunk requests
MAX_429_RETRIES = 5     # for minutely/hourly limits (daily limit stops the run)

# Daily variables available in ERA5 archive
DAILY_VARS = [
    "temperature_2m_mean",  # → temperature
    "precipitation_sum",  # → precipitation
    "wind_speed_10m_max",  # → wind_speed
    "wind_direction_10m_dominant",  # → wind_direction
    "et0_fao_evapotranspiration",  # → et0 (mm/day)
]

# Hourly variables, aggregated to daily mean
HOURLY_VARS = [
    "relative_humidity_2m",   # → humidity  (index 0)
    "boundary_layer_height",  # → blh       (index 1)
]


OUT_COLS = [
    "date", "location_name", "latitude", "longitude",
    "temperature", "wind_speed", "wind_direction", "precipitation",
    "humidity", "et0", "blh",
]


class DailyLimitExceeded(RuntimeError):
    """Open-Meteo daily quota hit — stop and resume tomorrow."""


def build_client() -> openmeteo_requests.Client:
    # 429 is handled in fetch_chunk() (daily vs. minutely limits differ),
    # so only transient server errors are retried here.
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=2.0,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return openmeteo_requests.Client(session=session)


def snap_to_grid(lat: float, lon: float) -> tuple[float, float]:
    """ERA5 returns the nearest 0.25° cell; stations sharing a cell share data."""
    return round(lat / GRID_DEG) * GRID_DEG, round(lon / GRID_DEG) * GRID_DEG


def year_chunks(date_from: str, date_to: str) -> list[tuple[str, str]]:
    start, end = pd.Timestamp(date_from), pd.Timestamp(date_to)
    chunks = []
    for year in range(start.year, end.year + 1):
        c_start = max(start, pd.Timestamp(f"{year}-01-01"))
        c_end = min(end, pd.Timestamp(f"{year}-12-31"))
        chunks.append((c_start.strftime("%Y-%m-%d"), c_end.strftime("%Y-%m-%d")))
    return chunks


def _call_api(om: openmeteo_requests.Client, params: dict):
    for attempt in range(1, MAX_429_RETRIES + 1):
        try:
            return om.weather_api(OM_URL, params=params)[0]
        except openmeteo_requests.OpenMeteoRequestsError as e:
            msg = str(e)
            if "Daily API request limit" in msg:
                raise DailyLimitExceeded(msg) from e
            if "limit exceeded" in msg.lower():  # minutely / hourly limit
                wait = 65 * attempt
                logger.warning(f"  Rate limited ({msg[-80:]}) — sleeping {wait}s")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"Still rate limited after {MAX_429_RETRIES} retries")


def fetch_chunk(
    om: openmeteo_requests.Client, lat: float, lon: float, start: str, end: str
) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": DAILY_VARS,
        "hourly": HOURLY_VARS,
        "timezone": "Asia/Kolkata",
    }
    response = _call_api(om, params)

    # --- Daily ---
    daily = response.Daily()
    daily_dates = pd.date_range(
        start=pd.Timestamp(daily.Time(), unit="s"),
        end=pd.Timestamp(daily.TimeEnd(), unit="s"),
        freq=pd.Timedelta(seconds=daily.Interval()),
        inclusive="left",
    )
    df = pd.DataFrame(
        {
            "date": daily_dates,
            "temperature": daily.Variables(0).ValuesAsNumpy(),
            "precipitation": daily.Variables(1).ValuesAsNumpy(),
            "wind_speed": daily.Variables(2).ValuesAsNumpy(),
            "wind_direction": daily.Variables(3).ValuesAsNumpy(),
            "et0": daily.Variables(4).ValuesAsNumpy(),
        }
    )
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    # --- Hourly humidity / BLH → daily mean ---
    hourly = response.Hourly()
    hourly_dates = pd.date_range(
        start=pd.Timestamp(hourly.Time(), unit="s"),
        end=pd.Timestamp(hourly.TimeEnd(), unit="s"),
        freq=pd.Timedelta(seconds=hourly.Interval()),
        inclusive="left",
    )
    df_h = pd.DataFrame(
        {
            "date":     pd.to_datetime(hourly_dates).normalize(),
            "humidity": hourly.Variables(0).ValuesAsNumpy(),
            "blh":      hourly.Variables(1).ValuesAsNumpy(),
        }
    )
    hourly_daily = df_h.groupby("date", as_index=False).agg(
        humidity=("humidity", "mean"),
        blh=("blh", "mean"),
    )
    return df.merge(hourly_daily, on="date", how="left")


def fetch_cell(om: openmeteo_requests.Client, lat: float, lon: float) -> pd.DataFrame:
    """Fetch one grid cell year by year; each year is cached so reruns resume."""
    cell_dir = CHUNK_DIR / f"{lat:.2f}_{lon:.2f}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for start, end in year_chunks(DATE_FROM, DATE_TO):
        path = cell_dir / f"{start}_{end}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
            continue
        logger.info(f"    chunk {start} → {end}")
        df = fetch_chunk(om, lat, lon, start, end)
        df.to_parquet(path, index=False)
        frames.append(df)
        time.sleep(REQUEST_SLEEP_S)
    return pd.concat(frames, ignore_index=True)


def load_station_coords() -> list[dict]:
    cache_path = CACHE_DIR / "delhi_locations.json"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"{cache_path} not found — run fetch_air_quality.py first"
        )
    locations = json.loads(cache_path.read_text(encoding="utf-8"))
    stations, seen = [], set()
    for loc in locations:
        name = loc.get("name", str(loc["id"]))
        coords = loc.get("coordinates", {})
        lat = coords.get("latitude")
        lon = coords.get("longitude")
        if lat is None or lon is None or name in seen:
            continue
        seen.add(name)
        stations.append({"name": name, "lat": lat, "lon": lon})
    return stations


def main():
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)

    stations = load_station_coords()
    logger.info(
        f"Fetching weather for {len(stations)} stations ({DATE_FROM} → {DATE_TO})"
    )

    # Group stations by ERA5 grid cell so each cell is fetched once
    cells: dict[tuple[float, float], list[dict]] = {}
    for st in stations:
        cells.setdefault(snap_to_grid(st["lat"], st["lon"]), []).append(st)
    logger.info(
        f"{len(stations)} stations → {len(cells)} ERA5 cells × "
        f"{len(year_chunks(DATE_FROM, DATE_TO))} yearly chunks"
    )

    om = build_client()
    frames = []
    for i, ((lat, lon), members) in enumerate(sorted(cells.items()), 1):
        logger.info(f"[{i}/{len(cells)}] cell ({lat:.2f}, {lon:.2f}) — {len(members)} stations")
        try:
            cell_df = fetch_cell(om, lat, lon)
        except DailyLimitExceeded as e:
            logger.error(f"Open-Meteo daily limit hit: {e}")
            logger.error("Progress saved in data/raw/weather_chunks/ — rerun tomorrow to resume.")
            sys.exit(2)
        for st in members:
            df = cell_df.copy()
            df["location_name"] = st["name"]
            df["latitude"] = st["lat"]
            df["longitude"] = st["lon"]
            frames.append(df[OUT_COLS])

    weather = pd.concat(frames, ignore_index=True)
    weather["date"] = pd.to_datetime(weather["date"])

    out_path = EXTERNAL_DIR / "weather.parquet"
    weather.to_parquet(out_path, index=False)
    logger.info(
        f"✓ {out_path.name}: {weather.shape[0]:,} rows × {weather.shape[1]} cols"
    )
    logger.info(f"  Stations: {weather['location_name'].nunique()}")
    logger.info(
        f"  Date: {weather['date'].min().date()} → {weather['date'].max().date()}"
    )
    logger.info(f"  Null %:\n{(weather.isna().mean() * 100).round(1).to_string()}")


if __name__ == "__main__":
    main()
