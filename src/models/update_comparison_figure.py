"""
Tạo lại model_comparison.png với final model.

Dùng feature_name_ của từng LightGBM model để tránh mismatch.
Metrics Ridge và Persistence lấy từ parquet hiện tại.
"""
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import RobustScaler

ROOT        = Path(__file__).parents[2]
MODELS_DIR  = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

plt.rcParams.update({
    "figure.dpi": 120,
    "font.size":  11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

RIDGE_FEATURES = [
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
]


def load(name):
    with open(MODELS_DIR / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


def inv_pred(model, X, scaler):
    return scaler.inverse_transform(
        model.predict(X).reshape(-1, 1)
    ).ravel().clip(0)


def compute(y_true, y_pred):
    return {
        "MAE":  round(mean_absolute_error(y_true, y_pred), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "R2":   round(r2_score(y_true, y_pred), 3),
    }


def main():
    train = pd.read_parquet(ROOT / "data/features/train.parquet")
    val   = pd.read_parquet(ROOT / "data/features/val.parquet")
    test  = pd.read_parquet(ROOT / "data/features/test.parquet")

    scaler  = load("target_scaler")
    ridge   = load("ridge")
    lgbm_e1 = load("lgbm_exp1")
    lgbm_e2 = load("lgbm_exp2")
    lgbm_e3 = load("lgbm_exp3_best")
    lgbm_fn = load("lgbm_final")

    # Feature names từ model (tránh mismatch)
    feats_e1 = lgbm_e1.feature_name_
    feats_e2 = lgbm_e2.feature_name_
    feats_e3 = lgbm_e3.feature_name_
    feats_fn = lgbm_fn.feature_name_

    print(f"Exp1 features: {len(feats_e1)}")
    print(f"Exp2 features: {len(feats_e2)}")
    print(f"Exp3 features: {len(feats_e3)}")
    print(f"Final features: {len(feats_fn)}")

    metrics = {}
    for split_name, df in [("val", val), ("test", test)]:
        y = df["pm25_target"].values
        # Check which features available
        avail = set(df.columns)

        e1_feats = [f for f in feats_e1 if f in avail]
        e2_feats = [f for f in feats_e2 if f in avail]
        e3_feats = [f for f in feats_e3 if f in avail]
        fn_feats = [f for f in feats_fn if f in avail]
        ri_feats = [f for f in RIDGE_FEATURES if f in avail]

        metrics[(split_name, "Persistence")]    = compute(y, df["pm25_lag1"].values)
        metrics[(split_name, "Ridge")]           = compute(y, ridge.predict(df[ri_feats]))
        metrics[(split_name, "LightGBM Exp1")]  = compute(y, inv_pred(lgbm_e1, df[e1_feats], scaler))
        metrics[(split_name, "LightGBM Exp2")]  = compute(y, inv_pred(lgbm_e2, df[e2_feats], scaler))
        metrics[(split_name, "LightGBM Exp3")]  = compute(y, inv_pred(lgbm_e3, df[e3_feats], scaler))
        metrics[(split_name, "Final\n(no weight)")]  = compute(y, inv_pred(lgbm_fn, df[fn_feats], scaler))

    # Print summary
    model_names = ["Persistence", "Ridge", "LightGBM Exp1",
                   "LightGBM Exp2", "LightGBM Exp3", "Final\n(no weight)"]
    print("\n" + "="*75)
    print(f"{'Model':22s}  {'Val MAE':>8}  {'Val R²':>7}  {'Test MAE':>9}  {'Test R²':>8}")
    print("="*75)
    for m in model_names:
        vm = metrics[("val",  m)]
        tm = metrics[("test", m)]
        print(f"{m.replace(chr(10),' '):22s}  {vm['MAE']:>8.2f}  {vm['R2']:>7.3f}  {tm['MAE']:>9.2f}  {tm['R2']:>8.3f}")
    print("="*75)

    # ── Figure ────────────────────────────────────────────────────────────────
    colors_val  = ["#b0c4de"] * 2 + ["#4a90d9", "#2166ac", "#08306b", "#1a7a1a"]
    colors_test = ["#f4a58a"] * 2 + ["#e05c2a", "#b83a0d", "#7f2000", "#2e7d32"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle("So sánh độ đo các model", fontsize=14, fontweight="bold", y=1.02)

    for ax, metric_key, ylabel in zip(
        axes,
        ["MAE", "RMSE", "R2"],
        ["µg/m³ (thấp hơn = tốt hơn)", "µg/m³ (thấp hơn = tốt hơn)", "R² (cao hơn = tốt hơn)"],
    ):
        val_scores  = [metrics[("val",  m)][metric_key] for m in model_names]
        test_scores = [metrics[("test", m)][metric_key] for m in model_names]

        x = np.arange(len(model_names))
        w = 0.35
        bars1 = ax.bar(x - w/2, val_scores,  w, label="Val (Oct'21–Sep'22)",  color=colors_val)
        bars2 = ax.bar(x + w/2, test_scores, w, label="Test (Feb–Dec 2025)", color=colors_test)

        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)

        ax.set_title(metric_key, fontweight="bold")
        ax.set_xticks(x)
        labels = [m.replace("LightGBM ", "LGBM\n") for m in model_names]
        ax.set_xticklabels(labels, fontsize=8)
        ax.legend(fontsize=8)
        ax.set_ylabel(ylabel)

        if metric_key == "R2":
            ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")

    plt.tight_layout()
    out = FIGURES_DIR / "model_comparison.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
