from pathlib import Path
import pandas as pd
from typing import Literal
import current_data_details


# ============================================================
# Configuration
# ============================================================

LEVEL: Literal["L2A", "L2B", "L3"] = current_data_details.LEVEL

GRID_AGGREGATION_DIR = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "grid_aggregation_parts"
)

OUTPUT_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "grid_aggregation.parquet"
)

DOMINANCE_THRESHOLD = 0.80


# ============================================================
# Aggregation columns
# ============================================================

GRID_KEYS = [
    "grid_x",
    "grid_y",
]


COUNT_COLUMNS = [
    "total_point_count",
    "landslide_point_count",
    "non_landslide_point_count",
    "elsus_valid_point_count",
    "vl_count",
    "l_count",
    "m_count",
    "h_count",
    "vh_count",
    "landslide_vl_count",
    "landslide_l_count",
    "landslide_m_count",
    "landslide_h_count",
    "landslide_vh_count",
    "non_landslide_vl_count",
    "non_landslide_l_count",
    "non_landslide_m_count",
    "non_landslide_h_count",
    "non_landslide_vh_count",
]


# ============================================================
# Find latest reduction
# ============================================================

def get_latest_reduction_files(
    base_dir: Path,
) -> tuple[Path | None, list[Path]]:

    reduction_directories = []

    for path in base_dir.glob("reduced_*"):

        if not path.is_dir():
            continue

        try:
            number = int(
                path.name.removeprefix(
                    "reduced_"
                )
            )
        except ValueError:
            continue

        reduction_directories.append(
            (number, path)
        )

    # --------------------------------------------------------
    # Reduced directories exist
    # --------------------------------------------------------

    if reduction_directories:

        latest_directory = max(
            reduction_directories,
            key=lambda item: item[0],
        )[1]

        files = sorted(
            latest_directory.glob(
                "*.parquet"
            )
        )

        return latest_directory, files

    # --------------------------------------------------------
    # No reduced directory yet
    # --------------------------------------------------------

    files = sorted(
        base_dir.glob("*.parquet")
    )

    return None, files


# ============================================================
# Determine final spatial verdict
# ============================================================

def determine_verdict(
    row: pd.Series,
) -> str:

    landslide_count = row[
        "landslide_point_count"
    ]

    non_landslide_count = row[
        "non_landslide_point_count"
    ]

    total_count = row[
        "total_point_count"
    ]

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if total_count == 0:
        return "drop"

    # --------------------------------------------------------
    # Pure landslide grid
    # --------------------------------------------------------

    if (
        landslide_count > 0
        and non_landslide_count == 0
    ):
        return "landslide"

    # --------------------------------------------------------
    # Pure non-landslide grid
    # --------------------------------------------------------

    if (
        non_landslide_count > 0
        and landslide_count == 0
    ):

        valid_elsus_count = row[
            "elsus_valid_point_count"
        ]

        # Cannot make the susceptibility decision
        # if no ELSUS point has a valid class.
        if valid_elsus_count == 0:
            return "drop"

        high_count = (
            row["h_count"]
            + row["vh_count"]
        )

        lower_count = (
            row["vl_count"]
            + row["l_count"]
        )

        if high_count > lower_count:
            return "drop"

        return "non_landslide"

    # --------------------------------------------------------
    # Mixed grid
    # --------------------------------------------------------

    landslide_fraction = (
        landslide_count / total_count
    )

    non_landslide_fraction = (
        non_landslide_count / total_count
    )

    if (
        landslide_fraction
        >= DOMINANCE_THRESHOLD
    ):
        return "landslide"

    if (
        non_landslide_fraction
        >= DOMINANCE_THRESHOLD
    ):
        return "non_landslide"

    return "drop"


# ============================================================
# Calculate final fractions
# ============================================================

def add_grid_fractions(
    grid_data: pd.DataFrame,
) -> pd.DataFrame:

    grid_data = grid_data.copy()

    total = (
        grid_data[
            "total_point_count"
        ]
        .replace(0, pd.NA)
    )

    # --------------------------------------------------------
    # Landslide status fractions
    # --------------------------------------------------------

    grid_data[
        "landslide_point_fraction"
    ] = (
        grid_data[
            "landslide_point_count"
        ]
        / total
    )

    grid_data[
        "non_landslide_point_fraction"
    ] = (
        grid_data[
            "non_landslide_point_count"
        ]
        / total
    )

    # --------------------------------------------------------
    # ELSUS fractions
    # --------------------------------------------------------

    for class_name, count_column in [
        ("vl", "vl_count"),
        ("l", "l_count"),
        ("m", "m_count"),
        ("h", "h_count"),
        ("vh", "vh_count"),
    ]:

        grid_data[
            f"{class_name}_fraction"
        ] = (
            grid_data[count_column]
            / total
        )

    # --------------------------------------------------------
    # Landslide × ELSUS fractions
    # --------------------------------------------------------

    landslide_total = (
        grid_data[
            "landslide_point_count"
        ]
        .replace(0, pd.NA)
    )

    for class_name in [
        "vl",
        "l",
        "m",
        "h",
        "vh",
    ]:

        count_column = (
            f"landslide_{class_name}_count"
        )

        grid_data[
            f"landslide_{class_name}_fraction"
        ] = (
            grid_data[count_column]
            / landslide_total
        )

    # --------------------------------------------------------
    # Non-landslide × ELSUS fractions
    # --------------------------------------------------------

    non_landslide_total = (
        grid_data[
            "non_landslide_point_count"
        ]
        .replace(0, pd.NA)
    )

    for class_name in [
        "vl",
        "l",
        "m",
        "h",
        "vh",
    ]:

        count_column = (
            f"non_landslide_{class_name}_count"
        )

        grid_data[
            f"non_landslide_{class_name}_fraction"
        ] = (
            grid_data[count_column]
            / non_landslide_total
        )

    return grid_data


# ============================================================
# Aggregate partial files
# ============================================================

def aggregate_files(
    parquet_files: list[Path],
) -> pd.DataFrame:

    print()
    print(
        f"Reading {len(parquet_files):,} "
        "aggregation files..."
    )

    dataframes = []

    for file_number, path in enumerate(
        parquet_files,
        start=1,
    ):

        print(
            f"  [{file_number:,}/{len(parquet_files):,}] "
            f"{path.name}"
        )

        dataframes.append(
            pd.read_parquet(path)
        )

    if not dataframes:
        raise ValueError(
            "No aggregation files were found."
        )

    data = pd.concat(
        dataframes,
        ignore_index=True,
    )

    print(
        f"Partial aggregation rows: "
        f"{len(data):,}"
    )

    # --------------------------------------------------------
    # Combine all partial occurrences of each grid
    # --------------------------------------------------------

    grid_data = (
        data
        .groupby(
            GRID_KEYS,
            as_index=False,
        )[COUNT_COLUMNS]
        .sum()
    )

    print(
        f"Complete unique grids: "
        f"{len(grid_data):,}"
    )

    return grid_data


# ============================================================
# Main
# ============================================================

def main() -> None:

    latest_directory, parquet_files = (
        get_latest_reduction_files(
            GRID_AGGREGATION_DIR
        )
    )

    if not parquet_files:
        raise FileNotFoundError(
            "No aggregation Parquet files found in "
            f"{GRID_AGGREGATION_DIR}"
        )

    if latest_directory is None:

        print(
            "No reduced_* directory found."
        )

        print(
            "Using Parquet files directly from:"
        )

        print(
            f"  {GRID_AGGREGATION_DIR}"
        )

    else:

        print(
            "Using latest reduction directory:"
        )

        print(
            f"  {latest_directory}"
        )

    # --------------------------------------------------------
    # Combine partial aggregations
    # --------------------------------------------------------

    grid_data = aggregate_files(
        parquet_files
    )

    # --------------------------------------------------------
    # Calculate final fractions
    # --------------------------------------------------------

    print()
    print("Calculating grid fractions...")

    grid_data = add_grid_fractions(
        grid_data
    )

    # --------------------------------------------------------
    # Determine final spatial verdict
    # --------------------------------------------------------

    print(
        "Assigning final spatial verdicts..."
    )

    grid_data["spatial_verdict"] = (
        grid_data.apply(
            determine_verdict,
            axis=1,
        )
    )

    grid_data["keep_for_model"] = (
        grid_data[
            "spatial_verdict"
        ]
        != "drop"
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    grid_data.to_parquet(
        OUTPUT_FILE,
        index=False,
        compression="snappy",
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("Final grid dataset:")
    print(
        f"  Total grids: "
        f"{len(grid_data):,}"
    )

    print()
    print("Spatial verdict counts:")

    print(
        grid_data[
            "spatial_verdict"
        ]
        .value_counts()
    )

    print()
    print(
        "Kept for model:"
    )

    print(
        grid_data[
            "keep_for_model"
        ]
        .value_counts()
    )

    print()
    print(
        f"Saved to:\n"
        f"  {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()