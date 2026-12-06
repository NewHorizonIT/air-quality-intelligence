"""
api/main.py — FastAPI backend cho Air Quality Intelligence Demo.

Luồng dữ liệu khi khởi động:
  1. Load models/lgbm_exp3_best.pkl (LightGBM tốt nhất, Optuna-tuned, 29 features)
  2. Load models/target_scaler.pkl  (RobustScaler dùng để inverse-transform output)
  3. Đọc data/features/test.parquet (Q4-2025)
  4. Chạy model.predict() → inverse_transform(scaler) → µg/m³ → lưu vào df["predicted"]
  5. Khởi tạo shap.TreeExplainer một lần để tái dùng per request

POST /api/predict có 2 đường:
  - Fast path   : (station, date) có trong test.parquet → dùng pre-computed features
  - Live path   : (station, date) KHÔNG trong test.parquet → gọi api/live.py:
                    * OpenAQ API → 62 ngày PM2.5 lịch sử
                    * Open-Meteo ERA5 → weather cho ngày đó
                    * Tính 29 features on-the-fly → model.predict() → SHAP

Chạy:
  uvicorn api.main:app --reload --port 8000
"""

import logging
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import requests
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Live feature engineering cho dự đoán ngoài Q4-2025
from api.live import build_live_features, get_sensor_map

logger = logging.getLogger(__name__)

# ── Đường dẫn tệp ──────────────────────────────────────────────────────────
ROOT         = Path(__file__).resolve().parent.parent
MODEL_PATH   = ROOT / "models" / "lgbm_exp3_best.pkl"
SCALER_PATH  = ROOT / "models" / "target_scaler.pkl"
TEST_PATH    = ROOT / "data" / "features" / "test.parquet"

# ── Danh sách 32 features theo đúng thứ tự model kỳ vọng ─────────────────
# Phải khớp với EXPERIMENTS["exp3"] trong src/models/train_lgbm.py
MODEL_FEATS = [
    # Temporal lag (5)
    "pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_lag7", "pm25_lag14",
    # Rolling mean (4)
    "pm25_roll7_mean", "pm25_roll14_mean", "pm25_roll30_mean", "pm25_roll60_mean",
    # Rolling std (2)
    "pm25_roll7_std", "pm25_roll14_std",
    # Rolling max (1)
    "pm25_roll7_max",
    # Rate of change (2)
    "pm25_delta1", "pm25_delta7",
    # Cyclical temporal encoding
    "month_sin", "month_cos", "dow_sin", "dow_cos",
    # Season dummies (autumn là baseline)
    "season_winter", "season_spring", "season_monsoon",
    # Diwali asymmetric features
    "diwali_countdown", "diwali_fallout",
    # City-wide background signal
    "city_pm25_lag1",
    # Weather features (ngày D)
    "temperature", "wind_speed", "wind_direction",
    "precipitation", "humidity", "et0",
    "blh",
    # Derived weather
    "ventilation_coeff", "is_stagnant", "is_low_blh",
    # Industrial proximity features (static per station)
    "dist_nearest_plant_km", "capacity_weighted_dist", "n_plants_50km",
    # Anomaly flag
    "covid_lockdown",
    # Next-day weather forecast (ngày D+1)
    "wind_speed_nextday", "precipitation_nextday", "temperature_nextday",
    # Stubble burning seasonal features
    "stubble_wind", "stubble_season",
]

# ── Ngưỡng AQI — phải khớp với evaluate.py::add_pm25_level() ────────────
def _level(pm25: float) -> str:
    """PM2.5 (µg/m³) → nhãn 5 bậc, dùng ngưỡng WHO 2021."""
    if pm25 <= 15:   return "Good"
    if pm25 <= 35:   return "Moderate"
    if pm25 <= 75:   return "Unhealthy"
    if pm25 <= 150:  return "Very Unhealthy"
    return "Hazardous"


# ── Per-season MAE (µg/m³) dùng làm confidence interval ─────────────────
# Nguồn: evaluation_report.csv từ lgbm_exp3_best trên split mới (1a)
# Monsoon từ val set, Autumn/Winter từ test set (Q4-2025)
# Spring ước tính từ dữ liệu cũ (không có trong test/val hiện tại)
_SEASON_MAE: dict[str, float] = {
    "Winter":  52.0,   # Dec–Feb, peak pollution
    "Spring":  23.0,   # Mar–May, estimate from prior evaluation
    "Monsoon": 10.0,   # Jun–Sep, clean season
    "Autumn":  43.0,   # Oct–Nov, Diwali + post-monsoon
}

def _season_from_month(month: int) -> str:
    if month in (12, 1, 2):    return "Winter"
    if month in (3, 4, 5):     return "Spring"
    if month in (6, 7, 8, 9):  return "Monsoon"
    return "Autumn"

def _confidence_interval(predicted_pm25: float, month: int) -> tuple[float, float]:
    """MAE-based CI cho prediction, lấy per-season MAE thay vì giá trị cứng."""
    mae = _SEASON_MAE.get(_season_from_month(month), 46.0)
    return round(max(0.0, predicted_pm25 - mae), 1), round(predicted_pm25 + mae, 1)


# ══════════════════════════════════════════════════════════════════════════════
# Startup: load model + data vào singleton module-level
# Làm 1 lần khi uvicorn import module này — không làm lại per request.
# ══════════════════════════════════════════════════════════════════════════════
print("[api] Loading lgbm_exp3_best.pkl …")
with open(MODEL_PATH, "rb") as fh:
    _model = pickle.load(fh)

print("[api] Loading target_scaler.pkl …")
with open(SCALER_PATH, "rb") as fh:
    _scaler = pickle.load(fh)

print("[api] Reading data/features/test.parquet …")
_df = pd.read_parquet(TEST_PATH)
_df["date"] = pd.to_datetime(_df["date"])

# Pre-compute predictions cho toàn bộ test set.
# Model output ở scaled space (RobustScaler) → inverse_transform → µg/m³, clip ≥ 0.
_raw = _model.predict(_df[MODEL_FEATS].astype(float))
_df["predicted"] = _scaler.inverse_transform(_raw.reshape(-1, 1)).ravel().clip(0)

# SHAP explainer khởi tạo 1 lần — TreeExplainer nhanh hơn KernelExplainer
# vì khai thác cấu trúc cây nội tại của LightGBM.
print("[api] Initialising shap.TreeExplainer …")
_explainer = shap.TreeExplainer(_model)

# Station metadata lookup: {name → {lat, lng}} cho live predict path
# Lấy từ test.parquet (đại diện đầy đủ 53 stations)
_station_meta: dict = (
    _df.groupby("location_name")
       .first()[["latitude", "longitude"]]
       .rename(columns={"latitude": "lat", "longitude": "lng"})
       .to_dict("index")
)

# Warm-up sensor cache ở background (không block startup)
print("[api] Loading sensor cache for live predictions …")
get_sensor_map()

print("[api] API ready on http://localhost:8000")


# ══════════════════════════════════════════════════════════════════════════════
# FastAPI app + CORS
# ══════════════════════════════════════════════════════════════════════════════
app = FastAPI(title="Air Quality Intelligence API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    # Cho phép Vite dev server (:5173) và CRA (:3000) gọi API
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic schema cho POST /predict ───────────────────────────────────────
class PredictRequest(BaseModel):
    station: str  # location_name chính xác từ endpoint /stations
    date: str     # ISO date string, e.g. "2025-10-15" (phải có trong test set)


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/stations
#
# Trả về 1 bản ghi tóm tắt per station:
#   - Toạ độ địa lý (lat/lng)
#   - PM2.5 quan sát mới nhất + mức AQI
#   - PM2.5 trung bình toàn test period (Q4-2025)
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/api/stations")
def get_stations():
    # Lấy index của ngày muộn nhất cho mỗi station
    latest_idx = _df.groupby("location_name")["date"].idxmax()
    latest = _df.loc[
        latest_idx, ["location_name", "latitude", "longitude", "pm25", "date"]
    ].copy()

    # Trung bình PM2.5 của từng station qua toàn bộ test period
    avg = _df.groupby("location_name")["pm25"].mean().rename("avg_pm25")
    latest = latest.join(avg, on="location_name")

    result = []
    for _, row in latest.iterrows():
        result.append({
            "name":        row["location_name"],
            "lat":         round(float(row["latitude"]),  6),
            "lng":         round(float(row["longitude"]), 6),
            "latest_pm25": round(float(row["pm25"]),      1),
            "avg_pm25":    round(float(row["avg_pm25"]),  1),
            "level":       _level(float(row["pm25"])),
            "date":        row["date"].date().isoformat(),
        })
    # Sort theo avg_pm25 giảm dần để Top-10 table hiển thị đúng mà không cần sort lại
    result.sort(key=lambda x: x["avg_pm25"], reverse=True)
    return result


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/daily
#
# Trung bình thành phố theo ngày: PM2.5 thực tế vs dự đoán của model.
#
# Lưu ý về alignment ngày:
#   - Mỗi row trong test.parquet chứa features của ngày D
#     và model dự đoán pm25_target = PM2.5 ngày D+1
#   - Để so sánh "actual vs predicted" trên cùng trục ngày,
#     ta shift cột "predicted" lên 1 ngày (prediction made on D-1 → target D)
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/api/daily")
def get_daily():
    # Aggregate daily mean qua tất cả 53 stations
    daily = (
        _df.groupby("date")
           .agg(actual=("pm25", "mean"), predicted=("predicted", "mean"))
           .reset_index()
           .sort_values("date")
    )
    # Shift predicted lên 1 ngày: prediction ngày D → hiển thị ở ngày D+1
    daily["predicted"] = daily["predicted"].shift(1)
    daily = daily.dropna(subset=["predicted"])

    return [
        {
            "date":      row["date"].date().isoformat(),
            "actual":    round(float(row["actual"]),    1),
            "predicted": round(float(row["predicted"]), 1),
        }
        for _, row in daily.iterrows()
    ]


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/history/{station}?days=N
#
# Trả về N ngày cuối của PM2.5 quan sát cho 1 station.
# Default days=30 (1 tháng để hiển thị context chart trên Prediction page).
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/api/history/{station}")
def get_history(station: str, days: int = 30):
    sub = _df[_df["location_name"] == station].sort_values("date")
    if sub.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Station '{station}' not found. "
                   "Call /api/stations to get valid station names.",
        )
    # tail(days): lấy N hàng cuối = N ngày gần nhất
    sub = sub.tail(days)
    return [
        {
            "date": row["date"].date().isoformat(),
            "pm25": round(float(row["pm25"]), 1),
        }
        for _, row in sub.iterrows()
    ]


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/predict
# Body: { "station": "...", "date": "YYYY-MM-DD" }
#
# Dual-path pipeline:
#   FAST PATH  : (station, date) có trong test.parquet → lookup features ngay
#   LIVE PATH  : (station, date) KHÔNG có → gọi api/live.py:
#                  * OpenAQ v3 → 31 ngày PM2.5 lịch sử của station
#                  * Open-Meteo ERA5/Forecast → weather cho ngày đó
#                  * Tính 25 features on-the-fly → model.predict() → SHAP
#
# Response bổ sung field "source": "test_set" | "live" để UI hiển thị badge.
# "actual_pm25" = null cho live path (ground truth chưa tồn tại).
# ══════════════════════════════════════════════════════════════════════════════
@app.post("/api/predict")
def predict(req: PredictRequest):
    # Parse date — bắt lỗi format trước khi truy vấn bất cứ thứ gì
    try:
        req_date = pd.to_datetime(req.date).normalize()
    except Exception:
        raise HTTPException(
            status_code=422,
            detail=f"Định dạng ngày không hợp lệ: '{req.date}'. Dùng YYYY-MM-DD.",
        )

    # Kiểm tra station hợp lệ — cần trước cả 2 path
    if req.station not in _station_meta:
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy trạm '{req.station}'. Gọi /api/stations để xem danh sách.",
        )

    # ── FAST PATH: lookup trong test.parquet ────────────────────────────────
    mask = (_df["location_name"] == req.station) & (_df["date"] == req_date)
    rows = _df[mask]

    if not rows.empty:
        row = rows.iloc[0]
        # astype(float) cast bool columns (season_*) → 0.0/1.0
        X = row[MODEL_FEATS].values.reshape(1, -1).astype(float)
        predicted_pm25 = float(
            _scaler.inverse_transform(_model.predict(X).reshape(-1, 1)).ravel().clip(0)[0]
        )
        shap_vals = _explainer.shap_values(X)[0]
        return _build_predict_response(
            station        = req.station,
            date_str       = req.date,
            X              = X,
            shap_vals      = shap_vals,
            predicted_pm25 = predicted_pm25,
            actual_pm25    = float(row["pm25_target"]),   # ground truth có sẵn
            is_live        = False,
        )

    # ── LIVE PATH: gọi OpenAQ + Open-Meteo để tính features real-time ───────
    logger.info("[predict] live-path cho station=%s date=%s", req.station, req.date)
    meta = _station_meta[req.station]   # {lat, lng} đã verify station tồn tại ở trên

    try:
        feat_dict = build_live_features(
            station     = req.station,
            lat         = meta["lat"],
            lng         = meta["lng"],
            target_date = req_date.date(),
        )
    except KeyError as e:
        # Thường do station không có sensor_id trong delhi_sensors.json
        raise HTTPException(status_code=503, detail=str(e))
    except EnvironmentError as e:
        # OPENAQ_API_KEY chưa được cấu hình trong .env
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        # Không đủ lịch sử PM2.5 để tính rolling features (< 30 ngày dữ liệu)
        raise HTTPException(status_code=422, detail=str(e))
    except requests.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Lỗi từ API bên ngoài: {e}")

    # Chuyển feature dict → numpy array theo đúng thứ tự MODEL_FEATS
    X = np.array(
        [float(feat_dict[f]) for f in MODEL_FEATS],
        dtype=float,
    ).reshape(1, -1)

    predicted_pm25 = float(
        _scaler.inverse_transform(_model.predict(X).reshape(-1, 1)).ravel().clip(0)[0]
    )
    shap_vals = _explainer.shap_values(X)[0]

    return _build_predict_response(
        station        = req.station,
        date_str       = req.date,
        X              = X,
        shap_vals      = shap_vals,
        predicted_pm25 = predicted_pm25,
        actual_pm25    = None,   # ground truth không có cho ngày ngoài test set
        is_live        = True,
    )


def _build_predict_response(
    station: str,
    date_str: str,
    X: "np.ndarray",
    shap_vals: "np.ndarray",
    predicted_pm25: float,
    actual_pm25: "float | None",
    is_live: bool,
) -> dict:
    """
    Tạo dict response chuẩn cho cả fast path và live path.
    actual_pm25 = None khi là live prediction.
    is_live = True để UI hiển thị badge "Live" thay vì "Test Set".
    """
    # SHAP values ở scaled space (RobustScaler) → đổi sang µg/m³ bằng cách nhân IQR.
    # Giống cách interpret.py xử lý: shap_values * scaler.scale_[0]
    shap_scale = float(_scaler.scale_[0])
    shap_items = sorted(
        [
            {
                "feature":       feat,
                "value":         round(float(sv) * shap_scale, 3),  # µg/m³
                "feature_value": round(float(X[0, i]), 3),
            }
            for i, (feat, sv) in enumerate(zip(MODEL_FEATS, shap_vals))
        ],
        key=lambda x: abs(x["value"]),
        reverse=True,
    )[:10]

    # Per-season confidence interval thay vì giá trị cứng ±10
    req_month = pd.to_datetime(date_str).month
    ci_low, ci_high = _confidence_interval(predicted_pm25, req_month)

    return {
        "station":         station,
        "date":            date_str,
        "predicted_pm25":  round(predicted_pm25, 1),
        "actual_pm25":     round(actual_pm25, 1) if actual_pm25 is not None else None,
        "level":           _level(predicted_pm25),
        "confidence_low":  ci_low,
        "confidence_high": ci_high,
        "shap_values":     shap_items,
        # Badge: "test_set" hiện "(Q4-2025)" | "live" hiện "(Real-time)"
        "source":          "live" if is_live else "test_set",
    }
