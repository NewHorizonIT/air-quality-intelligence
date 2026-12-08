"""
Ablation: sample weighting strategy.

4 variants — cùng hyperparams, chỉ thay đổi sample weights:
  no_weight   — uniform (baseline)
  pm25_only   — upweight Hazardous/Very Unhealthy
  season_only — upweight Winter/Autumn
  both        — kết hợp (current design)

So sánh trên:
  - Overall MAE / RMSE / R²
  - Hazardous MAE (PM2.5 > 150)
  - Winter + Autumn MAE
"""
import logging
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import RobustScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

ROOT         = Path(__file__).parents[2]
FEATURES_DIR = ROOT / "data" / "features"
MODELS_DIR   = ROOT / "models"

FEATURES = [
    "pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_lag7", "pm25_lag14",
    "pm25_roll7_mean", "pm25_roll14_mean", "pm25_roll30_mean", "pm25_roll60_mean",
    "pm25_roll7_std",  "pm25_roll14_std",  "pm25_roll7_max",
    "pm25_delta1", "pm25_delta7",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
    "season_winter", "season_spring", "season_monsoon",
    "diwali_countdown", "diwali_fallout",
    "temperature", "wind_speed", "wind_direction",
    "precipitation", "humidity", "et0",
    "ventilation_coeff", "is_stagnant",
    "dist_nearest_plant_km", "capacity_weighted_dist", "n_plants_50km",
    "covid_lockdown",
    "wind_speed_nextday", "precipitation_nextday", "temperature_nextday",
    "stubble_wind", "stubble_season",
]  # 40 features — same as "current" variant

# Dùng cùng hyperparams cho tất cả variants để isolate effect của sample weight
FIXED_PARAMS = {
    "objective":         "regression_l1",
    "metric":            "mae",
    "n_estimators":      800,
    "num_leaves":        127,
    "max_depth":         8,
    "learning_rate":     0.03,
    "min_child_samples": 30,
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "reg_alpha":         0.1,
    "reg_lambda":        1.0,
    "random_state":      42,
    "n_jobs":            -1,
    "verbose":           -1,
}

SEASON_MAP = {12: "Winter", 1: "Winter", 2: "Winter",
              3: "Spring",  4: "Spring",  5: "Spring",
              6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
              10: "Autumn", 11: "Autumn"}


# ── Weight functions ──────────────────────────────────────────────────────────

def w_uniform(y: pd.Series, dates: pd.Series) -> np.ndarray:
    return np.ones(len(y))

def w_pm25_only(y: pd.Series, dates: pd.Series) -> np.ndarray:
    return np.where(y > 150, 3.0, np.where(y > 75, 2.0, 1.0)).astype(float)

def w_season_only(y: pd.Series, dates: pd.Series) -> np.ndarray:
    month = pd.to_datetime(dates).dt.month.values
    return np.where(np.isin(month, [10, 11, 12, 1, 2]), 1.5, 1.0).astype(float)

def w_both(y: pd.Series, dates: pd.Series) -> np.ndarray:
    return w_pm25_only(y, dates) * w_season_only(y, dates)

WEIGHT_FNS = {
    "no_weight":   w_uniform,
    "pm25_only":   w_pm25_only,
    "season_only": w_season_only,
    "both":        w_both,
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def scale_y(y: pd.Series, scaler: RobustScaler) -> np.ndarray:
    return scaler.transform(y.values.reshape(-1, 1)).ravel()

def inv_pred(model, X: pd.DataFrame, scaler: RobustScaler) -> np.ndarray:
    return scaler.inverse_transform(model.predict(X).reshape(-1, 1)).ravel().clip(0)

def mae(y_true, y_pred) -> float:
    return round(mean_absolute_error(y_true, y_pred), 3)

def rmse(y_true, y_pred) -> float:
    return round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3)

def r2(y_true, y_pred) -> float:
    return round(r2_score(y_true, y_pred), 4)


def evaluate_subgroups(df: pd.DataFrame, y_pred: np.ndarray) -> dict:
    df = df.copy()
    df["y_pred"] = y_pred
    df["month"]  = pd.to_datetime(df["date"]).dt.month
    df["season"] = df["month"].map(SEASON_MAP)

    hazardous = df[df["pm25_target"] > 150]
    winter    = df[df["season"] == "Winter"]
    autumn    = df[df["season"] == "Autumn"]
    winter_autumn = df[df["season"].isin(["Winter", "Autumn"])]

    return {
        "hazardous_MAE":      mae(hazardous["pm25_target"], hazardous["y_pred"]) if len(hazardous) >= 5 else None,
        "hazardous_N":        len(hazardous),
        "winter_MAE":         mae(winter["pm25_target"], winter["y_pred"])       if len(winter) >= 5 else None,
        "autumn_MAE":         mae(autumn["pm25_target"], autumn["y_pred"])       if len(autumn) >= 5 else None,
        "winter_autumn_MAE":  mae(winter_autumn["pm25_target"], winter_autumn["y_pred"]) if len(winter_autumn) >= 5 else None,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    train = pd.read_parquet(FEATURES_DIR / "train.parquet")
    val   = pd.read_parquet(FEATURES_DIR / "val.parquet")
    test  = pd.read_parquet(FEATURES_DIR / "test.parquet")
    logger.info(f"Train {len(train):,} | Val {len(val):,} | Test {len(test):,}")

    with open(MODELS_DIR / "target_scaler.pkl", "rb") as f:
        scaler: RobustScaler = pickle.load(f)

    X_train, y_train = train[FEATURES], train["pm25_target"]
    X_val,   y_val   = val[FEATURES],   val["pm25_target"]
    X_test,  y_test  = test[FEATURES],  test["pm25_target"]

    y_train_s = scale_y(y_train, scaler)
    y_val_s   = scale_y(y_val,   scaler)

    rows = []

    for name, weight_fn in WEIGHT_FNS.items():
        logger.info(f"\n── {name} ──────────────────────────────────────────")
        sw = weight_fn(y_train, train["date"])
        logger.info(f"  Weight stats: min={sw.min():.1f}  max={sw.max():.1f}  "
                    f"mean={sw.mean():.2f}  sum={sw.sum():.0f}")

        model = lgb.LGBMRegressor(**FIXED_PARAMS)
        model.fit(
            X_train, y_train_s,
            sample_weight=sw,
            eval_set=[(X_val, y_val_s)],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=200),
            ],
        )

        pred_val  = inv_pred(model, X_val,  scaler)
        pred_test = inv_pred(model, X_test, scaler)

        val_overall  = {"MAE": mae(y_val,  pred_val),  "RMSE": rmse(y_val,  pred_val),  "R2": r2(y_val,  pred_val)}
        test_overall = {"MAE": mae(y_test, pred_test), "RMSE": rmse(y_test, pred_test), "R2": r2(y_test, pred_test)}
        test_sub     = evaluate_subgroups(test, pred_test)

        logger.info(f"  Val  — MAE={val_overall['MAE']:.2f}  RMSE={val_overall['RMSE']:.2f}  R²={val_overall['R2']:.3f}")
        logger.info(f"  Test — MAE={test_overall['MAE']:.2f}  RMSE={test_overall['RMSE']:.2f}  R²={test_overall['R2']:.3f}")
        logger.info(f"  Test Hazardous  — MAE={test_sub['hazardous_MAE']}  N={test_sub['hazardous_N']}")
        logger.info(f"  Test Winter     — MAE={test_sub['winter_MAE']}")
        logger.info(f"  Test Autumn     — MAE={test_sub['autumn_MAE']}")
        logger.info(f"  Test Win+Aut    — MAE={test_sub['winter_autumn_MAE']}")

        rows.append({
            "variant": name,
            "val_MAE":  val_overall["MAE"],  "val_RMSE":  val_overall["RMSE"],  "val_R2":  val_overall["R2"],
            "test_MAE": test_overall["MAE"], "test_RMSE": test_overall["RMSE"], "test_R2": test_overall["R2"],
            **{f"test_{k}": v for k, v in test_sub.items()},
        })

    df = pd.DataFrame(rows)
    print("\n" + "="*90)
    print("SAMPLE WEIGHT ABLATION — SUMMARY")
    print("="*90)
    cols_show = ["variant", "val_MAE", "test_MAE", "test_RMSE", "test_R2",
                 "test_hazardous_MAE", "test_winter_MAE", "test_autumn_MAE", "test_winter_autumn_MAE"]
    print(df[cols_show].to_string(index=False))
    print("="*90)

    out = ROOT / "reports" / "ablation_sample_weight.csv"
    df.to_csv(out, index=False)
    logger.info(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
