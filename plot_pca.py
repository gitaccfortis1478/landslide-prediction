from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from typing import Literal
import current_data_details


# ============================================================
# Configuration
# ============================================================

LEVEL: Literal["L2A", "L2B", "L3"] = current_data_details.LEVEL

DATA_PATH = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "model_dataset"
    / "landslide_multiclass_dataset.csv"
)


FEATURE_COLUMNS = [
    "vl_fraction",
    "l_fraction",
    "m_fraction",
    "h_fraction",
    "vh_fraction",

    "mean_height_ortho",
    "std_height_ortho",
    "mean_height_ellipse",
    "std_height_ellipse",

    "mean_rmse_ts",
    "std_rmse_ts",
    "mean_temporal_coherence",
    "std_temporal_coherence",
    "mean_amplitude_dispersion",
    "std_amplitude_dispersion",

    "mean_incidence_angle",
    "std_incidence_angle",
    "mean_track_angle",
    "std_track_angle",

    "mean_los_east",
    "std_los_east",
    "mean_los_north",
    "std_los_north",
    "mean_los_up",
    "std_los_up",

    "mean_mean_velocity",
    "std_mean_velocity",
    "mean_mean_velocity_std",
    "std_mean_velocity_std",

    "mean_acceleration",
    "std_acceleration",
    "mean_acceleration_std",
    "std_acceleration_std",

    "mean_seasonality",
    "std_seasonality",
    "mean_seasonality_std",
    "std_seasonality_std",

    "observation_1_age_at_cutoff",
    "mean_observation_1",
    "std_observation_1",

    "observation_2_age_at_cutoff",
    "mean_observation_2",
    "std_observation_2",

    "observation_3_age_at_cutoff",
    "mean_observation_3",
    "std_observation_3",

    "observation_4_age_at_cutoff",
    "mean_observation_4",
    "std_observation_4",
]


TARGET_COLUMN = "target_class"


# ============================================================
# Load dataset
# ============================================================

print(f"Loading: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print(f"Dataset shape: {df.shape}")


# ============================================================
# Check required columns
# ============================================================

required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        "The following required columns are missing:\n"
        + "\n".join(missing_columns)
    )


# ============================================================
# Prepare feature matrix
# ============================================================

X = df[FEATURE_COLUMNS].copy()

# Convert everything to numeric.
X = X.apply(pd.to_numeric, errors="coerce")

y = df[TARGET_COLUMN].copy()


# ============================================================
# Remove rows containing missing feature values
# ============================================================

valid_mask = X.notna().all(axis=1)

X = X.loc[valid_mask]
y = y.loc[valid_mask]

print(f"Rows before removing NaN: {len(df):,}")
print(f"Rows used for PCA:        {len(X):,}")
print(f"Rows removed:             {len(df) - len(X):,}")


# ============================================================
# Standardize features
# ============================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ============================================================
# PCA
# ============================================================

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)


print()
print("=" * 60)
print("PCA RESULTS")
print("=" * 60)

print(
    f"PC1 explained variance: "
    f"{pca.explained_variance_ratio_[0]:.4f}"
)

print(
    f"PC2 explained variance: "
    f"{pca.explained_variance_ratio_[1]:.4f}"
)

print(
    f"Total explained variance: "
    f"{pca.explained_variance_ratio_.sum():.4f}"
)


# ============================================================
# Create plotting DataFrame
# ============================================================

pca_df = pd.DataFrame(
    {
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        TARGET_COLUMN: y.values,
    }
)


# ============================================================
# Plot PCA
# ============================================================

plt.figure(figsize=(12, 9))

sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue=TARGET_COLUMN,
    alpha=0.45,
    s=25,
    linewidth=0,
)

plt.title("PCA of EGMS + ELSUS Model Features")

plt.xlabel(
    f"PC1 "
    f"({pca.explained_variance_ratio_[0] * 100:.2f}% variance)"
)

plt.ylabel(
    f"PC2 "
    f"({pca.explained_variance_ratio_[1] * 100:.2f}% variance)"
)

plt.legend(
    title="Target class",
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
)

plt.tight_layout()
plt.show()