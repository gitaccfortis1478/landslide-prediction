from pathlib import Path
import pandas as pd
from typing import Literal
import current_data_details


# ============================================================
# Configuration
# ============================================================

LEVEL: Literal["L2A", "L2B", "L3"] = current_data_details.LEVEL

GRID_AGGREGATION_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "grid_aggregation.parquet"
)

POINT_MAPPING_DIR = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "point_grid_mapping"
    / "landslide"
)

POSITIVE_EGMS_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "processed_data"
    / LEVEL
    / "EGMS_UGLC"
    / "all_positive_egms.csv"
)

UGLC_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "delimiter_fixed_data"
    / "UGLC"
    / "Final_UGLC_point.csv"
)

OUTPUT_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "grid_uglc_mapping.parquet"
)

CHUNK_SIZE = 100_000


# ============================================================
# Loading helpers
# ============================================================

def load_landslide_grids() -> pd.DataFrame:
    """Load the grid cells classified as landslide."""

    print("Loading final grid aggregation...")

    grid_data = pd.read_parquet(
        GRID_AGGREGATION_FILE,
        columns=[
            "grid_x",
            "grid_y",
            "spatial_verdict",
        ],
    )

    landslide_grids = (
        grid_data[
            grid_data["spatial_verdict"] == "landslide"
        ][
            ["grid_x", "grid_y"]
        ]
        .drop_duplicates()
    )

    print(
        f"Landslide grids: "
        f"{len(landslide_grids):,}"
    )

    return landslide_grids


def load_positive_pid_to_uglc_mapping() -> pd.DataFrame:
    """
    Load the PID → UGLC_ID relationship.

    This is kept separate from the EGMS spatial mapping because
    a PID can be used to connect the two datasets.
    """

    print()
    print("Loading EGMS PID → UGLC mapping...")

    positive_egms = pd.read_csv(
        POSITIVE_EGMS_FILE,
        usecols=[
            "pid",
            "uglc_id",
        ],
    )

    positive_egms["pid"] = (
        positive_egms["pid"]
        .astype("string")
        .str.strip()
    )

    positive_egms["uglc_id"] = pd.to_numeric(
        positive_egms["uglc_id"],
        errors="coerce",
    )

    positive_egms = (
        positive_egms
        .dropna(
            subset=[
                "pid",
                "uglc_id",
            ]
        )
        .drop_duplicates(
            subset=[
                "pid",
                "uglc_id",
            ]
        )
    )

    print(
        f"PID → UGLC relationships: "
        f"{len(positive_egms):,}"
    )

    return positive_egms


def load_uglc_metadata() -> pd.DataFrame:
    """Load UGLC event metadata."""

    print()
    print("Loading UGLC event metadata...")

    uglc_data = pd.read_csv(
        UGLC_FILE,
        usecols=[
            "UGLC_ID",
            "START DATE",
            "END DATE",
            "TYPE",
            "COUNTRY",
        ],
    )

    uglc_data["UGLC_ID"] = pd.to_numeric(
        uglc_data["UGLC_ID"],
        errors="coerce",
    )

    uglc_data["START DATE"] = pd.to_datetime(
        uglc_data["START DATE"],
        errors="coerce",
    )

    uglc_data["END DATE"] = pd.to_datetime(
        uglc_data["END DATE"],
        errors="coerce",
    )

    uglc_data = uglc_data.rename(
        columns={
            "UGLC_ID": "uglc_id",
            "START DATE": "event_start_date",
            "END DATE": "event_end_date",
            "TYPE": "uglc_type",
            "COUNTRY": "country",
        }
    )

    return uglc_data


# ============================================================
# Build relationships
# ============================================================

def build_grid_uglc_relationships(
    landslide_grids: pd.DataFrame,
    positive_egms: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build one row per (grid_x, grid_y, uglc_id).

    The EGMS point count represents the number of unique EGMS
    PIDs associated with that grid/event relationship.
    """

    mapping_files = sorted(
        POINT_MAPPING_DIR.glob("*.parquet")
    )

    if not mapping_files:
        raise FileNotFoundError(
            f"No mapping files found in "
            f"{POINT_MAPPING_DIR}"
        )

    print()
    print(
        f"Landslide point-grid mapping files: "
        f"{len(mapping_files):,}"
    )

    relationships = []

    for file_number, mapping_file in enumerate(
        mapping_files,
        start=1,
    ):
        print(
            f"  [{file_number:,}/{len(mapping_files):,}] "
            f"{mapping_file.name}"
        )

        mapping = pd.read_parquet(
            mapping_file,
            columns=[
                "pid",
                "grid_x",
                "grid_y",
            ],
        )

        # Only retain the 3,603 final landslide grids.
        mapping = mapping.merge(
            landslide_grids,
            on=[
                "grid_x",
                "grid_y",
            ],
            how="inner",
        )

        if mapping.empty:
            continue

        # Connect EGMS PID to its UGLC event.
        mapping = mapping.merge(
            positive_egms,
            on="pid",
            how="inner",
        )

        if mapping.empty:
            continue

        partial = (
            mapping
            .groupby(
                [
                    "grid_x",
                    "grid_y",
                    "uglc_id",
                ],
                as_index=False,
            )
            .agg(
                egms_point_count=(
                    "pid",
                    "nunique",
                )
            )
        )

        relationships.append(partial)

    if not relationships:
        raise RuntimeError(
            "No grid → UGLC relationships were found."
        )

    print()
    print("Combining grid → UGLC relationships...")

    relationships_data = pd.concat(
        relationships,
        ignore_index=True,
    )

    # The same grid/event relationship may occur in
    # multiple mapping files, so combine them here.
    relationships_data = (
        relationships_data
        .groupby(
            [
                "grid_x",
                "grid_y",
                "uglc_id",
            ],
            as_index=False,
        )[
            "egms_point_count"
        ]
        .sum()
    )

    return relationships_data


# ============================================================
# Add event metadata
# ============================================================

def add_event_metadata(
    relationships_data: pd.DataFrame,
    uglc_data: pd.DataFrame,
) -> pd.DataFrame:
    """Attach UGLC event metadata to each relationship."""

    relationships_data = relationships_data.merge(
        uglc_data,
        on="uglc_id",
        how="left",
    )

    event_counts = (
        relationships_data
        .groupby(
            [
                "grid_x",
                "grid_y",
            ],
            as_index=False,
        )
        .agg(
            uglc_event_count=(
                "uglc_id",
                "nunique",
            )
        )
    )

    relationships_data = relationships_data.merge(
        event_counts,
        on=[
            "grid_x",
            "grid_y",
        ],
        how="left",
    )

    return relationships_data


# ============================================================
# Diagnostics
# ============================================================

def print_diagnostics(
    landslide_grids: pd.DataFrame,
    relationships_data: pd.DataFrame,
) -> None:
    """Print relationship statistics."""

    mapped_grids = (
        relationships_data[
            [
                "grid_x",
                "grid_y",
            ]
        ]
        .drop_duplicates()
    )

    print()
    print("=" * 60)
    print("GRID → UGLC MAPPING")
    print("=" * 60)

    print()
    print(
        f"Total landslide grids: "
        f"{len(landslide_grids):,}"
    )

    print(
        f"Landslide grids with UGLC mapping: "
        f"{len(mapped_grids):,}"
    )

    unmapped_grid_count = (
        len(landslide_grids)
        - len(mapped_grids)
    )

    print(
        f"Landslide grids without UGLC mapping: "
        f"{unmapped_grid_count:,}"
    )

    print()
    print("UGLC event count per grid:")

    event_count_distribution = (
        relationships_data
        .drop_duplicates(
            subset=[
                "grid_x",
                "grid_y",
                "uglc_id",
            ]
        )
        .groupby(
            [
                "grid_x",
                "grid_y",
            ]
        )["uglc_id"]
        .nunique()
        .value_counts()
        .sort_index()
    )

    event_count_distribution.index.name = (
        "uglc_event_count"
    )

    print(event_count_distribution)

    multiple_event_grid_count = (
        event_count_distribution[
            event_count_distribution.index > 1
        ].sum()
    )

    print()
    print(
        "Grids with multiple UGLC events: "
        f"{multiple_event_grid_count:,}"
    )

    print()
    print(
        "Unique UGLC events represented: "
        f"{relationships_data['uglc_id'].nunique():,}"
    )

    print()
    print(
        "Unique grid → UGLC relationships: "
        f"{len(relationships_data):,}"
    )

    print()
    print(
        "Average grids per UGLC event: "
        f"{len(relationships_data) / relationships_data['uglc_id'].nunique():.2f}"
    )


# ============================================================
# Main
# ============================================================

def main() -> None:

    landslide_grids = load_landslide_grids()

    positive_egms = (
        load_positive_pid_to_uglc_mapping()
    )

    relationships_data = (
        build_grid_uglc_relationships(
            landslide_grids=landslide_grids,
            positive_egms=positive_egms,
        )
    )

    uglc_data = load_uglc_metadata()

    relationships_data = add_event_metadata(
        relationships_data=relationships_data,
        uglc_data=uglc_data,
    )

    print_diagnostics(
        landslide_grids=landslide_grids,
        relationships_data=relationships_data,
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    relationships_data.to_parquet(
        OUTPUT_FILE,
        index=False,
        compression="snappy",
    )

    print()
    print("Saved grid → UGLC mapping to:")
    print(f"  {OUTPUT_FILE}")


if __name__ == "__main__":
    main()