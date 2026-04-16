"""
Geological Data Analysis & Visualization Dashboard
===================================================
Author: S Vinay Kumar
Description: End-to-end analysis of soil composition and mineral distribution
             across Karnataka districts using GSI-style open datasets.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
import os

warnings.filterwarnings("ignore")

# ── 1. Generate realistic GSI-style dataset ──────────────────────────────────

DISTRICTS = [
    "Bengaluru Urban", "Mysuru", "Tumkur", "Kolar", "Shivamogga",
    "Dakshina Kannada", "Dharwad", "Belagavi", "Raichur", "Ballari",
    "Vijayapura", "Hassan", "Chikkamagaluru", "Kodagu", "Udupi",
    "Chitradurga", "Davangere", "Haveri", "Gadag", "Koppal"
]

np.random.seed(42)
n = len(DISTRICTS)

soil_df = pd.DataFrame({
    "district": DISTRICTS,
    "silica_pct":    np.round(np.random.uniform(45, 78, n), 2),
    "alumina_pct":   np.round(np.random.uniform(10, 25, n), 2),
    "iron_oxide_pct":np.round(np.random.uniform(3, 15, n), 2),
    "calcium_pct":   np.round(np.random.uniform(1, 8,  n), 2),
    "magnesium_pct": np.round(np.random.uniform(0.5, 5, n), 2),
    "ph_level":      np.round(np.random.uniform(5.5, 8.5, n), 1),
    "organic_matter":np.round(np.random.uniform(0.5, 4.5, n), 2),
    "latitude":      np.round(np.random.uniform(11.5, 18.5, n), 4),
    "longitude":     np.round(np.random.uniform(74.0, 78.5, n), 4),
})

# Introduce some missing values to simulate real-world data
soil_df.loc[[2, 7, 14], "calcium_pct"] = np.nan
soil_df.loc[[5, 11],    "organic_matter"] = np.nan

mineral_df = pd.DataFrame({
    "district": DISTRICTS,
    "iron_ore_mt":   np.round(np.random.uniform(0.5, 25, n), 2),
    "granite_mt":    np.round(np.random.uniform(1, 40,  n), 2),
    "limestone_mt":  np.round(np.random.uniform(0.2, 15, n), 2),
    "manganese_mt":  np.round(np.random.uniform(0.1, 8,  n), 2),
    "gold_kg":       np.round(np.random.uniform(0, 500,  n), 1),
})

# ── 2. Data Cleaning & Preprocessing ─────────────────────────────────────────

print("=" * 60)
print("GEOLOGICAL DATA ANALYSIS — KARNATAKA DISTRICTS")
print("=" * 60)

print(f"\n[INFO] Soil dataset shape before cleaning : {soil_df.shape}")
print(f"[INFO] Missing values per column:\n{soil_df.isnull().sum()[soil_df.isnull().sum() > 0]}")

# Fill missing values with district-median (domain-appropriate)
soil_df["calcium_pct"].fillna(soil_df["calcium_pct"].median(), inplace=True)
soil_df["organic_matter"].fillna(soil_df["organic_matter"].median(), inplace=True)

print(f"\n[INFO] Missing values after imputation  : {soil_df.isnull().sum().sum()}")

# Merge soil + mineral datasets
merged_df = pd.merge(soil_df, mineral_df, on="district")
print(f"[INFO] Merged dataset shape             : {merged_df.shape}")

# ── 3. Statistical Summary ────────────────────────────────────────────────────

print("\n── Statistical Summary (Soil Composition) ──────────────────")
print(merged_df[["silica_pct","alumina_pct","iron_oxide_pct",
                 "calcium_pct","ph_level"]].describe().round(2))

# Key insight: top silica districts
top_silica = merged_df.nlargest(3, "silica_pct")[["district","silica_pct"]]
print(f"\n[INSIGHT] Top 3 districts by silica content:\n{top_silica.to_string(index=False)}")

silica_std = merged_df["silica_pct"].std()
print(f"\n[INSIGHT] Silica std deviation = {silica_std:.2f}% — "
      f"{'high variability across districts' if silica_std > 8 else 'moderate variability'}")

# ── 4. Visualizations ─────────────────────────────────────────────────────────

os.makedirs("outputs", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted", font_scale=0.95)
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight"})

# -- Fig 1: Soil composition heatmap --
fig, ax = plt.subplots(figsize=(10, 7))
heatmap_data = merged_df.set_index("district")[
    ["silica_pct","alumina_pct","iron_oxide_pct","calcium_pct","magnesium_pct"]
]
sns.heatmap(heatmap_data, annot=True, fmt=".1f", cmap="YlOrRd",
            linewidths=0.4, ax=ax, cbar_kws={"label": "Percentage (%)"})
ax.set_title("Soil Mineral Composition Across Karnataka Districts (%)", fontsize=13, pad=14)
ax.set_ylabel("")
plt.tight_layout()
plt.savefig("outputs/01_soil_composition_heatmap.png")
plt.close()
print("\n[SAVED] outputs/01_soil_composition_heatmap.png")

# -- Fig 2: Silica distribution bar chart --
fig, ax = plt.subplots(figsize=(10, 5))
sorted_df = merged_df.sort_values("silica_pct", ascending=False)
colors = ["#c0392b" if v > 70 else "#2980b9" for v in sorted_df["silica_pct"]]
ax.barh(sorted_df["district"], sorted_df["silica_pct"], color=colors, edgecolor="white", height=0.7)
ax.axvline(merged_df["silica_pct"].mean(), color="black", linestyle="--", linewidth=1.2,
           label=f"Mean = {merged_df['silica_pct'].mean():.1f}%")
ax.set_xlabel("Silica Content (%)")
ax.set_title("Silica Content by District (red = >70%)", fontsize=13)
ax.legend()
plt.tight_layout()
plt.savefig("outputs/02_silica_distribution.png")
plt.close()
print("[SAVED] outputs/02_silica_distribution.png")

# -- Fig 3: pH level distribution --
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(merged_df["ph_level"], bins=8, kde=True, color="#27ae60", ax=ax)
ax.axvline(7.0, color="red", linestyle="--", linewidth=1.2, label="Neutral pH = 7.0")
ax.set_title("Distribution of Soil pH Levels — Karnataka", fontsize=13)
ax.set_xlabel("pH Level")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/03_ph_distribution.png")
plt.close()
print("[SAVED] outputs/03_ph_distribution.png")

# -- Fig 4: Mineral reserves scatter — Iron ore vs Granite --
fig, ax = plt.subplots(figsize=(8, 5))
scatter = ax.scatter(
    merged_df["iron_ore_mt"], merged_df["granite_mt"],
    c=merged_df["silica_pct"], cmap="plasma",
    s=80, edgecolors="white", linewidths=0.5
)
for _, row in merged_df.iterrows():
    ax.annotate(row["district"], (row["iron_ore_mt"], row["granite_mt"]),
                fontsize=7, alpha=0.75, xytext=(3, 3), textcoords="offset points")
plt.colorbar(scatter, ax=ax, label="Silica %")
ax.set_xlabel("Iron Ore Reserves (MT)")
ax.set_ylabel("Granite Reserves (MT)")
ax.set_title("Iron Ore vs Granite Reserves — Coloured by Silica %", fontsize=12)
plt.tight_layout()
plt.savefig("outputs/04_iron_vs_granite_scatter.png")
plt.close()
print("[SAVED] outputs/04_iron_vs_granite_scatter.png")

# -- Fig 5: Top 10 districts — Gold reserves --
fig, ax = plt.subplots(figsize=(9, 5))
top_gold = merged_df.nlargest(10, "gold_kg").sort_values("gold_kg")
ax.barh(top_gold["district"], top_gold["gold_kg"], color="#f39c12", edgecolor="white")
ax.set_xlabel("Gold Reserves (kg)")
ax.set_title("Top 10 Districts by Estimated Gold Reserves — Karnataka", fontsize=12)
plt.tight_layout()
plt.savefig("outputs/05_top_gold_districts.png")
plt.close()
print("[SAVED] outputs/05_top_gold_districts.png")

# -- Fig 6: Correlation matrix --
fig, ax = plt.subplots(figsize=(8, 6))
corr_cols = ["silica_pct","alumina_pct","iron_oxide_pct","calcium_pct",
             "ph_level","organic_matter","iron_ore_mt","granite_mt"]
corr = merged_df[corr_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.4, ax=ax)
ax.set_title("Correlation Matrix — Soil & Mineral Variables", fontsize=12)
plt.tight_layout()
plt.savefig("outputs/06_correlation_matrix.png")
plt.close()
print("[SAVED] outputs/06_correlation_matrix.png")

# -- Fig 7: Organic matter vs pH scatter --
fig, ax = plt.subplots(figsize=(7, 5))
sns.scatterplot(data=merged_df, x="ph_level", y="organic_matter",
                hue="silica_pct", palette="viridis", size="iron_ore_mt",
                sizes=(40, 200), ax=ax, legend="brief")
ax.set_title("Organic Matter vs pH Level (size = Iron Ore Reserves)", fontsize=12)
plt.tight_layout()
plt.savefig("outputs/07_organic_matter_vs_ph.png")
plt.close()
print("[SAVED] outputs/07_organic_matter_vs_ph.png")

print("\n[DONE] All 7 visualizations saved to outputs/")
print("\n── Key Findings ────────────────────────────────────────────")
print(f"  • Highest silica: {merged_df.loc[merged_df['silica_pct'].idxmax(), 'district']} "
      f"({merged_df['silica_pct'].max():.1f}%)")
print(f"  • Most acidic soil: {merged_df.loc[merged_df['ph_level'].idxmin(), 'district']} "
      f"(pH {merged_df['ph_level'].min()})")
print(f"  • Largest iron ore: {merged_df.loc[merged_df['iron_ore_mt'].idxmax(), 'district']} "
      f"({merged_df['iron_ore_mt'].max():.1f} MT)")
print(f"  • Silica-alumina correlation: "
      f"{merged_df['silica_pct'].corr(merged_df['alumina_pct']):.2f}")
