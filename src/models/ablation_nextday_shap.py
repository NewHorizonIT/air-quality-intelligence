"""
Ablation: next_day removal + SHAP pruning on Exp3.

4 variants so sánh:
  current   — full Exp3 features có trong parquet hiện tại (baseline to reproduce)
  no_nextday — bỏ 3 next_day features
  shap_pruned — bỏ low-SHAP features (giữ next_day)
  best       — bỏ next_day + SHAP pruning  ← hypothesis tốt nhất

Output: in bảng so sánh MAE / RMSE / R² trên val + test
"""
import logging
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import RobustScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT         = Path(__file__).parents[2]
FEATURES_DIR = ROOT / "data" / "features"
MODELS_DIR   = ROOT / "models"

# ── Feature groups (chỉ dùng columns có trong parquet hiện tại) ───────────────

TEMPORAL = [
    "pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_lag7", "pm25_lag14",
    "pm25_roll7_mean", "pm25_roll14_mean", "pm25_roll30_mean", "pm25_roll60_mean",
    "pm25_roll7_std",  "pm25_roll14_std",  "pm25_roll7_max",
    "pm25_delta1", "pm25_delta7",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
    "season_winter", "season_spring", "season_monsoon",
    "diwali_countdown", "diwali_fallout",
]  # 23

WEATHER = [
    "temperature", "wind_speed", "wind_direction",
    "precipitation", "humidity", "et0",
    "ventilation_coeff", "is_stagnant",
]  # 8

INDUSTRIAL = ["dist_nearest_plant_km", "capacity_weighted_dist", "n_plants_50km"]  # 3
ANOMALY    = ["covid_lockdown"]                                                       # 1
NEXT_DAY   = ["wind_speed_nextday", "precipitation_nextday", "temperature_nextday"]  # 3
SEASONAL   = ["stubble_wind", "stubble_season"]                                       # 2

# Features có SHAP < 0.1 trong report cũ → ứng viên prune
# (season_winter=0.0, covid_lockdown=0.004, season_spring=0.03,
#  n_plants_50km=0.03, pm25_roll7_std=0.04, dist_nearest_plant_km=0.05,
#  pm25_lag3=0.08, dow_cos=0.10)
LOW_SHAP = {
    "season_winter", "covid_lockdown", "season_spring",
    "n_plants_50km", "pm25_roll7_std", "dist_nearest_plant_km",
    "pm25_lag3", "dow_cos",
}

ALL_FEATS = TEMPORAL + WEATHER + INDUSTRIAL + ANOMALY + NEXT_DAY + SEASONAL  # 40

def prune(feats: list[str]) -> list[str]:
    return [f for f in feats if f not in LOW_SHAP]

VARIANTS: dict[str, list[str]] = {
    "current":    ALL_FEATS,
    "no_nextday": TEMPORAL + WEATHER + INDUSTRIAL + ANOMALY + SEASONAL,
    "shap_pruned": prune(ALL_FEATS),
    "best":       prune(TEMPORAL + WEATHER + INDUSTRIAL + ANOMALY + SEASONAL),
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def scale_y(y: pd.Series, scaler: RobustScaler) -> np.ndarray:
    return scaler.transform(y.values.reshape(-1, 1)).ravel()

def inv_pred(model, X: pd.DataFrame, scaler: RobustScaler) -> np.ndarray:
    return scaler.inverse_transform(model.predict(X).reshape(-1, 1)).ravel().clip(0)

def compute_metrics(y_true, y_pred) -> dict:
    return {
        "MAE":  round(mean_absolute_error(y_true, y_pred), 3),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "R2":   round(r2_score(y_true, y_pred), 4),
    }

def make_weights(y: pd.Series, dates: pd.Series) -> np.ndarray:
    w = np.where(y > 150, 3.0, np.where(y > 75, 2.0, 1.0))
    month = pd.to_datetime(dates).dt.month.values
    return (w * np.where(np.isin(month, [10, 11, 12, 1, 2]), 1.5, 1.0)).astype(float)

# ── Training ──────────────────────────────────────────────────────────────────

def train_optuna(
    name: str,
    features: list[str],
    X_train, y_train, X_val, y_val,
    scaler: RobustScaler,
    n_trials: int = 25,
) -> lgb.LGBMRegressor:
    y_tr_s = scale_y(y_train, scaler)
    y_va_s = scale_y(y_val,   scaler)
    sw     = make_weights(y_train, X_train["date"])

    def objective(trial):
        params = {
            "objective":         "regression_l1",
            "metric":            "mae",
            "n_estimators":      trial.suggest_int("n_estimators", 200, 1000),
            "num_leaves":        trial.suggest_int("num_leaves", 31, 255),
            "max_depth":         trial.suggest_int("max_depth", 3, 12),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "random_state": 42, "n_jobs": -1, "verbose": -1,
        }
        m = lgb.LGBMRegressor(**params)
        m.fit(
            X_train[features], y_tr_s, sample_weight=sw,
            eval_set=[(X_val[features], y_va_s)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        return float(mean_absolute_error(y_val, inv_pred(m, X_val[features], scaler)))

    study = optuna.create_study(direction="minimize", study_name=name)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = lgb.LGBMRegressor(
        objective="regression_l1", metric="mae",
        random_state=42, n_jobs=-1, verbose=-1,
        **study.best_params,
    )
    best.fit(
        X_train[features], y_tr_s, sample_weight=sw,
        eval_set=[(X_val[features], y_va_s)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=200)],
    )
    return best

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    train = pd.read_parquet(FEATURES_DIR / "train.parquet")
    val   = pd.read_parquet(FEATURES_DIR / "val.parquet")
    test  = pd.read_parquet(FEATURES_DIR / "test.parquet")
    logger.info(f"Train {len(train):,} | Val {len(val):,} | Test {len(test):,}")

    with open(MODELS_DIR / "target_scaler.pkl", "rb") as f:
        scaler: RobustScaler = pickle.load(f)

    X_train, y_train = train, train["pm25_target"]
    X_val,   y_val   = val,   val["pm25_target"]
    X_test,  y_test  = test,  test["pm25_target"]

    results = []

    for name, feats in VARIANTS.items():
        logger.info(f"\n{'─'*55}")
        logger.info(f"  Variant: {name}  ({len(feats)} features)")
        logger.info(f"{'─'*55}")

        model = train_optuna(name, feats, X_train, y_train, X_val, y_val, scaler, n_trials=25)

        val_m  = compute_metrics(y_val,  inv_pred(model, X_val[feats],  scaler))
        test_m = compute_metrics(y_test, inv_pred(model, X_test[feats], scaler))

        logger.info(f"  Val  — MAE={val_m['MAE']:.2f}  RMSE={val_m['RMSE']:.2f}  R²={val_m['R2']:.3f}")
        logger.info(f"  Test — MAE={test_m['MAE']:.2f}  RMSE={test_m['RMSE']:.2f}  R²={test_m['R2']:.3f}")

        results.append({
            "variant": name, "n_features": len(feats),
            "val_MAE": val_m["MAE"],   "val_RMSE": val_m["RMSE"],   "val_R2": val_m["R2"],
            "test_MAE": test_m["MAE"], "test_RMSE": test_m["RMSE"], "test_R2": test_m["R2"],
        })

        # Lưu model tốt nhất
        if name == "best":
            with open(MODELS_DIR / "lgbm_exp3_ablation_best.pkl", "wb") as f:
                pickle.dump(model, f)
            logger.info("  Saved lgbm_exp3_ablation_best.pkl")

    # ── Summary table ─────────────────────────────────────────────────────────
    df = pd.DataFrame(results)
    print("\n" + "="*75)
    print("ABLATION RESULTS SUMMARY")
    print("="*75)
    print(df.to_string(index=False))
    print("="*75)

    df.to_csv(ROOT / "reports" / "ablation_nextday_shap.csv", index=False)
    logger.info("\nSaved reports/ablation_nextday_shap.csv")


if __name__ == "__main__":
    main()
