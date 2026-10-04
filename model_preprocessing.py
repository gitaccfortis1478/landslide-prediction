from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from data_column_utilities import get_observation_history_columns, get_target_columns_and_no_landslide_columns
import current_data_details

# TARGET_CLASS_NAMES = [
#     "landslide_in_next_1_to_7_days",
#     "landslide_in_next_8_to_14_days",
#     "landslide_in_next_15_to_21_days",
#     "landslide_in_next_22_to_28_days",
#     "no_landslide_within_next_28_days",
# ]

NUMBER_OF_PREVIOUS_OBSERVATIONS_TO_CONSIDER = current_data_details.NUMBER_OF_PREVIOUS_OBSERVATIONS_TO_CONSIDER

TARGET_CLASS_RANGES = current_data_details.TARGET_CLASS_RANGES

TARGET_CLASS_NAMES, _ = get_target_columns_and_no_landslide_columns(TARGET_CLASS_RANGES)

OBSERVATION_HISTORY_COLUMNS = get_observation_history_columns(NUMBER_OF_PREVIOUS_OBSERVATIONS_TO_CONSIDER)

TARGET_CLASS_TO_INDEX = {
    name: index for index, name in enumerate(TARGET_CLASS_NAMES)
}

IDENTIFIER_COLUMNS = ["grid_x", "grid_y", "cutoff_date"]

# MODEL_FEATURE_COLUMNS = [
#     "vl_fraction", "l_fraction", "m_fraction", "h_fraction", "vh_fraction",
#     "mean_height_ortho", "std_height_ortho",
#     "mean_height_ellipse", "std_height_ellipse",
#     "mean_rmse_ts", "std_rmse_ts",
#     "mean_temporal_coherence", "std_temporal_coherence",
#     "mean_amplitude_dispersion", "std_amplitude_dispersion",
#     "mean_incidence_angle", "std_incidence_angle",
#     "mean_track_angle", "std_track_angle",
#     "mean_los_east", "std_los_east",
#     "mean_los_north", "std_los_north",
#     "mean_los_up", "std_los_up",
#     "mean_mean_velocity", "std_mean_velocity",
#     "mean_mean_velocity_std", "std_mean_velocity_std",
#     "mean_acceleration", "std_acceleration",
#     "mean_acceleration_std", "std_acceleration_std",
#     "mean_seasonality", "std_seasonality",
#     "mean_seasonality_std", "std_seasonality_std",
#     *OBSERVATION_HISTORY_COLUMNS
# ]

MODEL_FEATURE_COLUMNS = [
    "mean_height_ortho", "std_height_ortho",
    "mean_height_ellipse", "std_height_ellipse",
    "mean_rmse_ts", "std_rmse_ts",
    "mean_temporal_coherence", "std_temporal_coherence",
    "mean_amplitude_dispersion", "std_amplitude_dispersion",
    "mean_incidence_angle", "std_incidence_angle",
    "mean_track_angle", "std_track_angle",
    "mean_los_east", "std_los_east",
    "mean_los_north", "std_los_north",
    "mean_los_up", "std_los_up",
    "mean_mean_velocity", "std_mean_velocity",
    "mean_mean_velocity_std", "std_mean_velocity_std",
    "mean_acceleration", "std_acceleration",
    "mean_acceleration_std", "std_acceleration_std",
    "mean_seasonality", "std_seasonality",
    "mean_seasonality_std", "std_seasonality_std",
    *OBSERVATION_HISTORY_COLUMNS
]


def load_multiclass_dataset(file_path: str | Path) -> pd.DataFrame:
    """Load only the columns required by the first multiclass model."""
    file_path = Path(file_path)
    required_columns = [*IDENTIFIER_COLUMNS, *MODEL_FEATURE_COLUMNS, "target_class"]

    header = pd.read_csv(file_path, nrows=0)
    missing = [column for column in required_columns if column not in header.columns]
    if missing:
        raise ValueError("Missing required columns:\n" + "\n".join(missing))

    dtype_map: dict[str, Any] = {column: "float32" for column in MODEL_FEATURE_COLUMNS}
    dtype_map.update({"grid_x": "int32", "grid_y": "int32", "target_class": "string"})

    return pd.read_csv(
        file_path,
        usecols=required_columns,
        dtype=dtype_map,
        parse_dates=["cutoff_date"],
    )


def validate_multiclass_dataset(data: pd.DataFrame) -> None:
    """Validate columns, targets, and row-level identifiers."""
    required_columns = [*IDENTIFIER_COLUMNS, *MODEL_FEATURE_COLUMNS, "target_class"]
    missing = [column for column in required_columns if column not in data.columns]
    if missing:
        raise ValueError("Missing required columns:\n" + "\n".join(missing) + f"{TARGET_CLASS_NAMES = }")

    unknown_targets = sorted(
        set(data["target_class"].dropna().unique()) - set(TARGET_CLASS_NAMES)
    )
    if unknown_targets:
        raise ValueError("Unknown target classes:\n" + "\n".join(unknown_targets))

    duplicates = data.duplicated(subset=IDENTIFIER_COLUMNS).sum()
    if duplicates:
        raise ValueError(
            f"Found {duplicates:,} duplicate (grid_x, grid_y, cutoff_date) rows."
        )


def drop_incomplete_rows(data: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop rows with missing values in any selected model feature or target."""
    columns = [*MODEL_FEATURE_COLUMNS, "target_class"]
    mask = data[columns].isna().any(axis=1)
    removed = int(mask.sum())
    return data.loc[~mask].copy(), removed


def create_grid_groups(data: pd.DataFrame) -> np.ndarray:
    """Return one group ID per spatial grid."""
    return (
        data["grid_x"].astype(str)
        + "_"
        + data["grid_y"].astype(str)
    ).to_numpy()


def split_by_grid(
    data: pd.DataFrame,
    test_size: float = 0.20,
    validation_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train/validation/test while keeping each grid in one split."""
    if not 0 < test_size < 1 or not 0 < validation_size < 1:
        raise ValueError("Split sizes must be between 0 and 1.")
    if test_size + validation_size >= 1:
        raise ValueError("test_size + validation_size must be < 1.")

    groups = create_grid_groups(data)
    first = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(first.split(data, groups=groups))

    train_val = data.iloc[train_val_idx].copy()
    test = data.iloc[test_idx].copy()

    relative_validation_size = validation_size / (1.0 - test_size)
    train_val_groups = create_grid_groups(train_val)
    second = GroupShuffleSplit(
        n_splits=1,
        test_size=relative_validation_size,
        random_state=random_state + 1,
    )
    train_idx, validation_idx = next(second.split(train_val, groups=train_val_groups))

    return (
        train_val.iloc[train_idx].copy(),
        train_val.iloc[validation_idx].copy(),
        test,
    )


def create_feature_preprocessor() -> Pipeline:
    """Create the reusable imputation + standardization pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def fit_feature_preprocessor(train_data: pd.DataFrame) -> Pipeline:
    """Fit preprocessing on training data only."""
    preprocessor = create_feature_preprocessor()
    preprocessor.fit(train_data[MODEL_FEATURE_COLUMNS])
    return preprocessor


def transform_features(data: pd.DataFrame, preprocessor: Pipeline) -> np.ndarray:
    """Transform model features with an already-fitted preprocessor."""
    return np.asarray(
        preprocessor.transform(data[MODEL_FEATURE_COLUMNS]),
        dtype=np.float32,
    )


def encode_target(target: pd.Series) -> np.ndarray:
    """Encode target names using the fixed five-class ordering."""
    encoded = target.map(TARGET_CLASS_TO_INDEX)
    if encoded.isna().any():
        raise ValueError("Unable to encode one or more target classes.")
    return encoded.to_numpy(dtype=np.int32)


def compute_training_class_weights(y_train: np.ndarray) -> dict[int, float]:
    """Compute balanced class weights using training labels only."""
    classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    return {int(class_id): float(weight) for class_id, weight in zip(classes, weights)}


def save_preprocessor(preprocessor: Pipeline, file_path: str | Path) -> None:
    """Persist the fitted preprocessing pipeline."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, file_path)


def load_preprocessor(file_path: str | Path) -> Pipeline:
    """Load a fitted preprocessing pipeline."""
    return joblib.load(file_path)