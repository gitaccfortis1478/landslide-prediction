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
# Main
# ============================================================

def main() -> None:

    # --------------------------------------------------------
    # Load final grid dataset
    # --------------------------------------------------------

    print("Loading final grid aggregation...")

    grid_data = pd.read_parquet(
        GRID_AGGREGATION_FILE,
        columns=[
            "grid_x",
            "grid_y",
            "spatial_verdict",
        ],
    )

    landslide_grids = grid_data[
        grid_data["spatial_verdict"] == "landslide"
    ][
        ["grid_x", "grid_y"]
    ].drop_duplicates()

    print(
        f"Landslide grids: "
        f"{len(landslide_grids):,}"
    )

    # --------------------------------------------------------
    # Read positive EGMS → UGLC mapping
    # --------------------------------------------------------

    print()
    print("Loading EGMS → UGLC mapping...")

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

    positive_egms = positive_egms.dropna(
        subset=[
            "pid",
            "uglc_id",
        ]
    ).drop_duplicates(
        subset=[
            "pid",
            "uglc_id",
        ]
    )

    print(
        f"Positive EGMS rows: "
        f"{len(positive_egms):,}"
    )

    # --------------------------------------------------------
    # Process point mapping files
    # --------------------------------------------------------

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
        f"Mapping files: "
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

        # ----------------------------------------------------
        # Restrict to grids that survived as landslide grids
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Map PID → UGLC ID
        # ----------------------------------------------------

        mapping = mapping.merge(
            positive_egms,
            on="pid",
            how="inner",
        )

        if mapping.empty:
            continue

        # ----------------------------------------------------
        # Count observations per grid × UGLC event
        # ----------------------------------------------------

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

    # --------------------------------------------------------
    # No mappings found
    # --------------------------------------------------------

    if not relationships:

        raise RuntimeError(
            "No landslide-grid → UGLC relationships "
            "were found."
        )

    # --------------------------------------------------------
    # Combine partial relationships
    # --------------------------------------------------------

    print()
    print("Combining grid → UGLC relationships...")

    relationships_data = pd.concat(
        relationships,
        ignore_index=True,
    )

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

    # --------------------------------------------------------
    # Load UGLC event metadata
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Attach event metadata
    # --------------------------------------------------------

    relationships_data = relationships_data.merge(
        uglc_data,
        on="uglc_id",
        how="left",
    )

    # --------------------------------------------------------
    # Number of UGLC events per grid
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Save diagnostic mapping
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    relationships_data.to_parquet(
        OUTPUT_FILE,
        index=False,
        compression="snappy",
    )

    # ========================================================
    # Diagnostics
    # ========================================================

    print()
    print("=" * 60)
    print("GRID → UGLC DIAGNOSTICS")
    print("=" * 60)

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
        event_counts[
            "uglc_event_count"
        ]
        .value_counts()
        .sort_index()
    )

    print(event_count_distribution)

    print()
    print(
        "Grids with multiple UGLC events:"
    )

    multiple_event_grids = event_counts[
        event_counts["uglc_event_count"] > 1
    ]

    print(
        len(multiple_event_grids)
    )

    print()
    print(
        "Unique UGLC events represented: "
        f"{relationships_data['uglc_id'].nunique():,}"
    )

    print()
    print(
        "Saved diagnostic mapping to:"
    )

    print(
        f"  {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()