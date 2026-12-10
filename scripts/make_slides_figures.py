"""
Tao 2 figure cho slide:
1. pipeline_diagram.png
2. feature_groups.png
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

OUT = "reports/figures"

plt.rcParams.update({"font.family": "DejaVu Sans"})

# ============================================================
# Figure 1: Pipeline Diagram
# ============================================================
fig, ax = plt.subplots(figsize=(17, 7))
ax.set_xlim(0, 17)
ax.set_ylim(0, 7)
ax.axis("off")
fig.patch.set_facecolor("#f8f9fa")


def box(ax, x, y, w, h, text, color, fontsize=9, textcolor="white"):
    p = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.15,rounding_size=0.25",
        facecolor=color, edgecolor="white", linewidth=2, zorder=3,
    )
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            color=textcolor, fontweight="bold", zorder=4,
            multialignment="center", linespacing=1.4)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="#666", lw=2.0,
                        mutation_scale=18),
        zorder=2,
    )


# ---- Column headers ----
for x, label in [(2.5, "NGUON DU LIEU"), (7.0, "XU LY"), (11.5, "FEATURE ENGINEERING"), (15.0, "OUTPUT")]:
    ax.text(x, 6.65, label, ha="center", fontsize=11,
            fontweight="bold", color="#333")

# ---- Column 1: Sources ----
box(ax, 2.5, 5.5, 4.2, 0.9, "OpenAQ v3 API\n59 tram  |  2022-2025  |  124k rows", "#2166ac")
box(ax, 2.5, 3.9, 4.2, 0.9, "Open-Meteo ERA5\nKhi tuong per-station  |  BLH", "#35978f")
box(ax, 2.5, 2.3, 4.2, 0.9, "WRI Power Plant DB\nNha may fossil trong 50km", "#d6604d")

# ---- Column 2: Cleaning ----
box(ax, 7.0, 5.5, 3.8, 0.9,
    "Drop station < 30 ngay\nConvert ppb -> ug/m3  |  Drop negatives\nOutlier cap  |  City-relative filter",
    "#2166ac")
box(ax, 7.0, 3.9, 3.8, 0.9,
    "Bounds validation per variable\nForward fill <= 3 ngay",
    "#35978f")
box(ax, 7.0, 2.3, 3.8, 0.9,
    "Fossil fuels only\nDrop missing coords/capacity=0\nDeduplicate <= 1km",
    "#d6604d")

# ---- Column 3: Features ----
box(ax, 11.5, 4.1, 3.8, 3.8,
    "40 Features\n" + "-"*18 + "\nTemporal (14)\nlag 1/2/3/7/14 | rolling | delta\nDiwali | city_pm25_lag1\n\nWeather (10)\ntemp | wind | BLH | ventilation\n\nIndustrial (3)\ndist | capacity_weighted\n\nOther (13)\nnext-day wx | stubble\ncyclical | season | covid",
    "#444444")

# ---- Column 4: Output ----
box(ax, 15.0, 5.5, 3.2, 1.0, "LightGBM\n+ Optuna 50 trials", "#1a4f8b")
box(ax, 15.0, 3.9, 3.2, 0.9, "Test MAE = 22.2 ug/m3\nR2 = 0.81", "#2e7d32")
box(ax, 15.0, 2.3, 3.2, 0.8, "FastAPI + React\nWeb Platform", "#6a1b9a")

# ---- Arrows ----
arrow(ax, 4.6, 5.5, 5.1, 5.5)
arrow(ax, 4.6, 3.9, 5.1, 3.9)
arrow(ax, 4.6, 2.3, 5.1, 2.3)

arrow(ax, 8.9, 5.5, 9.6, 4.9)
arrow(ax, 8.9, 3.9, 9.6, 4.2)
arrow(ax, 8.9, 2.3, 9.6, 3.5)

arrow(ax, 13.4, 4.5, 13.4, 5.3)
arrow(ax, 15.0, 5.0, 15.0, 4.4)
arrow(ax, 15.0, 3.45, 15.0, 2.7)

# ---- Split label ----
ax.text(8.5, 1.2,
        "Temporal Split  ---  Train: 2018-2021  |  Val: 2021-2022  |  Test: 2025",
        ha="center", fontsize=9.5, color="#444",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff3cd", edgecolor="#bbb"))

ax.set_title("Pipeline Tong Quan  -  Air Quality Intelligence Platform",
             fontsize=13, fontweight="bold", pad=8, color="#222")

plt.tight_layout()
plt.savefig(f"{OUT}/pipeline_diagram.png", dpi=130, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print("Done: pipeline_diagram.png")


# ============================================================
# Figure 2: Feature Groups Overview
# ============================================================
fig, ax = plt.subplots(figsize=(16, 6.5))
ax.set_xlim(0, 16)
ax.set_ylim(0, 6.5)
ax.axis("off")
fig.patch.set_facecolor("#f8f9fa")

GROUPS = [
    {
        "name": "Temporal\n(14 features)",
        "color": "#2166ac",
        "x": 1.4,
        "items": [
            "pm25_lag1 / lag2 / lag3",
            "pm25_lag7 / lag14",
            "roll7_mean / roll14_mean",
            "roll30_mean / roll60_mean",
            "roll7_std / roll14_std",
            "roll7_max",
            "delta1 / delta7",
        ],
    },
    {
        "name": "Cyclical + Season\n(7 features)",
        "color": "#1b7837",
        "x": 4.3,
        "items": [
            "month_sin / month_cos",
            "dow_sin / dow_cos",
            "season_winter",
            "season_spring",
            "season_monsoon",
        ],
    },
    {
        "name": "Diwali + City\n(3 features)",
        "color": "#762a83",
        "x": 7.0,
        "items": [
            "diwali_countdown",
            "diwali_fallout",
            "city_pm25_lag1",
        ],
    },
    {
        "name": "Weather\n(10 features)",
        "color": "#35978f",
        "x": 9.7,
        "items": [
            "temperature / wind_speed",
            "wind_direction / precipitation",
            "humidity / et0 / blh",
            "ventilation_coeff",
            "is_stagnant / is_low_blh",
        ],
    },
    {
        "name": "Industrial\n(3 features)",
        "color": "#d6604d",
        "x": 12.4,
        "items": [
            "dist_nearest_plant_km",
            "capacity_weighted_dist",
            "n_plants_50km",
        ],
    },
    {
        "name": "Next-Day + Stubble\n(+ covid) (6 features)",
        "color": "#e08214",
        "x": 15.1,
        "items": [
            "wind_speed_nextday",
            "precipitation_nextday",
            "temperature_nextday",
            "stubble_wind",
            "stubble_season",
            "covid_lockdown",
        ],
    },
]

ax.text(8.0, 6.3, "40 Features - 6 Nhom  |  Moi row = 1 cap (Tram, Ngay)",
        ha="center", fontsize=13, fontweight="bold", color="#222")

for g in GROUPS:
    x = g["x"]
    color = g["color"]
    # Header box
    p = FancyBboxPatch((x - 1.25, 4.6), 2.5, 1.0,
                       boxstyle="round,pad=0.1,rounding_size=0.2",
                       facecolor=color, edgecolor="white", linewidth=2, zorder=3)
    ax.add_patch(p)
    ax.text(x, 5.1, g["name"], ha="center", va="center", fontsize=9,
            color="white", fontweight="bold", zorder=4, multialignment="center")

    # Feature list
    for i, item in enumerate(g["items"]):
        y_item = 4.1 - i * 0.52
        ax.text(x, y_item, item, ha="center", va="center", fontsize=8,
                color="#222",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          edgecolor=color, linewidth=1.2, alpha=0.9))

# Count badge
counts = [14, 7, 3, 10, 3, 6]
colors_ = [g["color"] for g in GROUPS]
xs = [g["x"] for g in GROUPS]

for x, c, col in zip(xs, counts, colors_):
    ax.text(x, 0.35, f"{c} features", ha="center", fontsize=8.5,
            color=col, fontweight="bold")

# Target
ax.text(8.0, -0.1,
        "TARGET:  pm25_target  =  PM2.5 tai tram s, ngay t+1",
        ha="center", fontsize=10, color="#b30000", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff0f0", edgecolor="#b30000"))

plt.tight_layout()
plt.savefig(f"{OUT}/feature_groups.png", dpi=130, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print("Done: feature_groups.png")
