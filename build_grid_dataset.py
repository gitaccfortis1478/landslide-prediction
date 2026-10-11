from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from typing import Literal
import current_data_details


# ============================================================
# Configuration
# ============================================================

LEVEL: Literal["L2A", "L2B", "L3"] = current_data_details.LEVEL

POSITIVE_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "positive_ids.csv"
)

NEGATIVE_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "negative_ids.csv"
)

OUTPUT_DIR = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
)

POINT_MAPPING_DIR = OUTPUT_DIR / "point_grid_mapping"

GRID_AGGREGATION_DIR = (
    OUTPUT_DIR / "grid_aggregation_parts"
)

GRID_SIZE_METERS = 500

CHUNK_SIZE = 100_000

RESET_OUTPUT = False


# ============================================================
# ELSUS classes
# ============================================================

ELSUS_CLASSES = {
    1: "very_low",
    2: "low",
    3: "moderate",
    4: "high",
    5: "very_high",
}


# ============================================================
# Columns
# ============================================================

MAPPING_COLUMNS = [
    "pid",
    "latitude",
    "longitude",
    "source_egms_product",
    "landslide_status",
    "elsus_class",
    "grid_x",
    "grid_y",
]


AGGREGATION_COLUMNS = [
    "grid_x",
    "grid_y",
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
# CRS transformer
# ============================================================

WGS84_TO_EPSG3035 = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:3035",
    always_xy=True,
)


# ============================================================
# Output setup
# ============================================================

def prepare_output_directories() -> None:
    if RESET_OUTPUT and OUTPUT_DIR.exists():
        import shutil

        print("Removing existing grid dataset...")
        shutil.rmtree(OUTPUT_DIR)

    (POINT_MAPPING_DIR / "landslide").mkdir(
        parents=True,
        exist_ok=True,
    )

    (POINT_MAPPING_DIR / "non_landslide").mkdir(
        parents=True,
        exist_ok=True,
    )

    GRID_AGGREGATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# Prepare point chunk
# ============================================================

def prepare_chunk(
    chunk: pd.DataFrame,
    status: str,
) -> pd.DataFrame:

    chunk = chunk.copy()

    chunk["pid"] = (
        chunk["pid"]
        .astype("string")
        .str.strip()
    )

    chunk["source_egms_product"] = (
        chunk["source_egms_product"]
        .astype("string")
        .str.strip()
    )

    chunk["latitude"] = pd.to_numeric(
        chunk["latitude"],
        errors="coerce",
    )

    chunk["longitude"] = pd.to_numeric(
        chunk["longitude"],
        errors="coerce",
    )

    chunk["elsus_class"] = pd.to_numeric(
        chunk["elsus_class"],
        errors="coerce",
    )

    chunk = chunk.dropna(
        subset=[
            "pid",
            "latitude",
            "longitude",
        ]
    ).copy()

    x, y = WGS84_TO_EPSG3035.transform(
        chunk["longitude"].to_numpy(),
        chunk["latitude"].to_numpy(),
    )

    chunk["grid_x"] = (
        np.floor(
            np.asarray(x) / GRID_SIZE_METERS
        ).astype(np.int64)
    )

    chunk["grid_y"] = (
        np.floor(
            np.asarray(y) / GRID_SIZE_METERS
        ).astype(np.int64)
    )

    chunk["landslide_status"] = status

    return chunk


# ============================================================
# Create partial aggregation
# ============================================================

def create_grid_aggregation(
    mapping: pd.DataFrame,
) -> pd.DataFrame:

    data = mapping.copy()

    data["is_landslide"] = (
        data["landslide_status"]
        == "landslide"
    )

    data["is_non_landslide"] = (
        data["landslide_status"]
        == "non_landslide"
    )

    data["has_elsus"] = (
        data["elsus_class"].isin(
            ELSUS_CLASSES.keys()
        )
    )

    # --------------------------------------------------------
    # Basic indicators
    # --------------------------------------------------------

    data["total_point_count"] = 1

    data["landslide_point_count"] = (
        data["is_landslide"].astype(np.int64)
    )

    data["non_landslide_point_count"] = (
        data["is_non_landslide"].astype(np.int64)
    )

    data["elsus_valid_point_count"] = (
        data["has_elsus"].astype(np.int64)
    )

    # --------------------------------------------------------
    # ELSUS indicators
    # --------------------------------------------------------

    class_columns = {
        1: "vl_count",
        2: "l_count",
        3: "m_count",
        4: "h_count",
        5: "vh_count",
    }

    for class_number, column in class_columns.items():
        data[column] = (
            data["elsus_class"]
            .eq(class_number)
            .astype(np.int64)
        )

    # --------------------------------------------------------
    # Landslide × ELSUS
    # --------------------------------------------------------

    for class_number, column in class_columns.items():

        output_column = (
            f"landslide_{column}"
        )

        data[output_column] = (
            data["is_landslide"]
            & data["elsus_class"].eq(class_number)
        ).astype(np.int64)

    # --------------------------------------------------------
    # Non-landslide × ELSUS
    # --------------------------------------------------------

    for class_number, column in class_columns.items():

        output_column = (
            f"non_landslide_{column}"
        )

        data[output_column] = (
            data["is_non_landslide"]
            & data["elsus_class"].eq(class_number)
        ).astype(np.int64)

    # --------------------------------------------------------
    # Aggregate this chunk
    # --------------------------------------------------------

    aggregation_columns = [
        column
        for column in AGGREGATION_COLUMNS
        if column not in {"grid_x", "grid_y"}
    ]

    aggregated = (
        data
        .groupby(
            ["grid_x", "grid_y"],
            as_index=False,
        )[aggregation_columns]
        .sum()
    )

    return aggregated[
        AGGREGATION_COLUMNS
    ]


# ============================================================
# Process one input file
# ============================================================

def process_input_file(
    input_path: Path,
    status: Literal["landslide", "non_landslide"],
) -> None:

    output_dir = (
        POINT_MAPPING_DIR / status
    )

    print()
    print(f"Processing: {input_path}")
    print(f"Status: {status}")

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            input_path,
            chunksize=CHUNK_SIZE,
        ),
        start=1,
    ):

        mapping_path = (
            output_dir
            / f"part_{chunk_number:06d}.parquet"
        )

        aggregation_path = (
            GRID_AGGREGATION_DIR
            / f"{status}_{chunk_number:06d}.parquet"
        )

        # ----------------------------------------------------
        # Restart support
        # ----------------------------------------------------

        if (
            not RESET_OUTPUT
            and mapping_path.exists()
            and aggregation_path.exists()
        ):
            print(
                f"  Skipping chunk {chunk_number}: "
                "already processed"
            )
            continue

        # ----------------------------------------------------
        # Point → grid
        # ----------------------------------------------------

        mapping = prepare_chunk(
            chunk,
            status,
        )

        mapping = mapping[
            MAPPING_COLUMNS
        ]

        # ----------------------------------------------------
        # Save point mapping
        # ----------------------------------------------------

        mapping.to_parquet(
            mapping_path,
            index=False,
            compression="snappy",
        )

        # ----------------------------------------------------
        # Create partial aggregation
        # ----------------------------------------------------

        aggregation = (
            create_grid_aggregation(mapping)
        )

        aggregation.to_parquet(
            aggregation_path,
            index=False,
            compression="snappy",
        )

        print(
            f"  Chunk {chunk_number}: "
            f"{len(mapping):,} points, "
            f"{len(aggregation):,} grids"
        )


# ============================================================
# Main
# ============================================================

def main() -> None:

    print("Preparing output directories...")
    prepare_output_directories()

    process_input_file(
        POSITIVE_FILE,
        "landslide",
    )

    process_input_file(
        NEGATIVE_FILE,
        "non_landslide",
    )

    print()
    print("Grid dataset construction complete.")


if __name__ == "__main__":
    main()