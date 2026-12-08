"""
Final model: Exp3 features + no sample weighting + Optuna 50 trials.

Ablation đã chứng minh uniform weights tốt hơn trên mọi metric.

Output:
    models/lgbm_final.pkl
    reports/final_model_metrics.csv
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
REPORTS_DIR  = ROOT / "reports"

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
]  # 40 features

SEASON_MAP = {12: "Winter", 1: "Winter", 2: "Winter",
              3: "Spring",  4: "Spring",  5: "Spring",
              6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
              10: "Autumn", 11: "Autumn"}

WHO_BINS   = [0, 15, 35, 75, 150, float("inf")]
WHO_LABELS = ["Good", "Moderate", "Unhealthy", "Very Unhealthy", "Hazardous"]


def scale_y(y, scaler):
    return scaler.transform(y.values.reshape(-1, 1)).ravel()

def inv_pred(model, X, scaler):
    return scaler.inverse_transform(model.predict(X).reshape(-1, 1)).ravel().clip(0)

def metrics(y_true, y_pred):
    return {
        "MAE":  round(mean_absolute_error(y_true, y_pred), 3),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "R2":   round(r2_score(y_true, y_pred), 4),
        "N":    len(y_true),
    }


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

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

    # ── Optuna tuning ─────────────────────────────────────────────────────────
    logger.info("\n── Optuna 50 trials (no sample weights) ──────────────────")

    def objective(trial):
        params = {
            "objective":         "regression_l1",
            "metric":            "mae",
            "n_estimators":      trial.suggest_int("n_estimators", 200, 1200),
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
            X_train, y_train_s,
            eval_set=[(X_val, y_val_s)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        return float(mean_absolute_error(y_val, inv_pred(m, X_val, scaler)))

    study = optuna.create_study(direction="minimize", study_name="lgbm_final")
    study.optimize(objective, n_trials=50, show_progress_bar=True)

    logger.info(f"  Best val MAE : {study.best_value:.3f}")
    logger.info(f"  Best params  : {study.best_params}")

    # ── Train final model ─────────────────────────────────────────────────────
    logger.info("\n── Training final model with best params ─────────────────")
    final = lgb.LGBMRegressor(
        objective="regression_l1", metric="mae",
        random_state=42, n_jobs=-1, verbose=-1,
        **study.best_params,
    )
    final.fit(
        X_train, y_train_s,
        eval_set=[(X_val, y_val_s)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
    )

    # ── Overall metrics ───────────────────────────────────────────────────────
    pred_val  = inv_pred(final, X_val,  scaler)
    pred_test = inv_pred(final, X_test, scaler)

    logger.info("\n── Overall ───────────────────────────────────────────────")
    val_m  = metrics(y_val,  pred_val)
    test_m = metrics(y_test, pred_test)
    logger.info(f"  Val  — MAE={val_m['MAE']:.2f}  RMSE={val_m['RMSE']:.2f}  R²={val_m['R2']:.3f}")
    logger.info(f"  Test — MAE={test_m['MAE']:.2f}  RMSE={test_m['RMSE']:.2f}  R²={test_m['R2']:.3f}")

    rows = []
    rows.append({"split": "val",  "group": "overall", "subgroup": "all", **val_m})
    rows.append({"split": "test", "group": "overall", "subgroup": "all", **test_m})

    # ── By season ─────────────────────────────────────────────────────────────
    logger.info("\n── By season (test) ──────────────────────────────────────")
    test_df = test.copy()
    test_df["y_pred"] = pred_test
    test_df["season"] = pd.to_datetime(test_df["date"]).dt.month.map(SEASON_MAP)

    for season in ["Winter", "Spring", "Monsoon", "Autumn"]:
        sub = test_df[test_df["season"] == season]
        if len(sub) < 5:
            continue
        m = metrics(sub["pm25_target"], sub["y_pred"])
        logger.info(f"  {season:8s}  MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}  R²={m['R2']:.3f}  N={m['N']}")
        rows.append({"split": "test", "group": "season", "subgroup": season, **m})

    # ── By pollution level ────────────────────────────────────────────────────
    logger.info("\n── By pollution level (test) ─────────────────────────────")
    test_df["level"] = pd.cut(test_df["pm25_target"], bins=WHO_BINS, labels=WHO_LABELS)

    for level in WHO_LABELS:
        sub = test_df[test_df["level"] == level]
        if len(sub) < 5:
            continue
        m = metrics(sub["pm25_target"], sub["y_pred"])
        logger.info(f"  {level:16s}  MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}  N={m['N']}")
        rows.append({"split": "test", "group": "level", "subgroup": level, **m})

    # ── Save ──────────────────────────────────────────────────────────────────
    with open(MODELS_DIR / "lgbm_final.pkl", "wb") as f:
        pickle.dump(final, f)
    logger.info("\n✓ Saved models/lgbm_final.pkl")

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / "final_model_metrics.csv", index=False)
    logger.info("✓ Saved reports/final_model_metrics.csv")

    logger.info(f"\n── Best hyperparams ──────────────────────────────────────")
    for k, v in study.best_params.items():
        logger.info(f"  {k:22s} = {v}")


if __name__ == "__main__":
    main()
