from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Iterator
import math
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
from typing import Literal
import current_data_details


# ============================================================
# Configuration
# ============================================================


LEVEL: Literal["L2A", "L2B", "L3"] = current_data_details.LEVEL

FINAL_GRID_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "grid_aggregation_filtered.parquet"
)

GRID_UGLC_MAPPING_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "grid_uglc_mapping.parquet"
)

POINT_GRID_MAPPING_DIR = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "point_grid_mapping"
)

EGMS_DATA_DIR = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "downloaded_data"
    / "EGMS"
    / LEVEL
)

EGMS_UGLC_DATA_DIR = (
    EGMS_DATA_DIR
    / "EGMS_UGLC_Points"
)

UGLC_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "delimiter_fixed_data"
    / "UGLC"
    / "Final_UGLC_point.csv"
)

OUTPUT_DIR = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
)

FINAL_OUTPUT_FILE = (
    OUTPUT_DIR
    / "grid_aggregation_final_with_point_aggregations.parquet"
)


# ============================================================
# Temporary directories
# ============================================================

TEMP_DIR = (
    OUTPUT_DIR
    / "_final_aggregation_temp"
)

PRODUCT_MAPPING_DIR = (
    TEMP_DIR
    / "mapping_by_product"
)

PRODUCT_PARTIAL_DIR = (
    TEMP_DIR
    / "product_partials"
)


# ============================================================
# Processing configuration
# ============================================================

EGMS_READ_CHUNK_SIZE = 500_000

# Number of features processed simultaneously during the
# final merge.
#
# This is deliberately kept small so that the final merge
# does not allocate several GB of RAM.
FINAL_MERGE_FEATURE_BLOCK_SIZE = 20


# ============================================================
# EGMS static numerical features
# ============================================================

NON_AGGREGATABLE_COLUMNS = {
    "pid",
    "cluster_label",
    "mp_type",
    "latitude",
    "longitude",
    "easting",
    "northing",
    "line",
    "pixel",
}


STATIC_EGMS_FEATURE_COLUMNS = [
    "height_ortho",
    "height_ellipse",
    "rmse_ts",
    "temporal_coherence",
    "amplitude_dispersion",
    "incidence_angle",
    "track_angle",
    "los_east",
    "los_north",
    "los_up",
    "mean_velocity",
    "mean_velocity_std",
    "acceleration",
    "acceleration_std",
    "seasonality",
    "seasonality_std",
]


# ============================================================
# Global grid lookup
# ============================================================

CURRENT_GRID_LOOKUP: dict[
    tuple[int, int],
    int,
] = {}


# ============================================================
# Utility
# ============================================================

def log(message: str) -> None:
    timestamp = time.strftime("%H:%M:%S")
    print(
        f"[{timestamp}] {message}",
        flush=True,
    )


def cleanup_memory() -> None:
    gc.collect()


def is_date_column(column: str) -> bool:
    """
    Return True for EGMS observation-date columns such as:

        20200101
        20200107
        20240825
    """

    return (
        isinstance(column, str)
        and len(column) == 8
        and column.isdigit()
    )


# ============================================================
# Load final grids
# ============================================================

def load_final_grids() -> tuple[
    pd.DataFrame,
    dict[tuple[int, int], int],
]:
    """
    Load the authoritative final grid dataset.

    Only grids present here are allowed into the final output.
    """

    log("Loading final grid dataset...")

    final_grids = pd.read_parquet(
        FINAL_GRID_FILE
    )

    final_grids["grid_x"] = (
        final_grids["grid_x"]
        .astype(np.int64)
    )

    final_grids["grid_y"] = (
        final_grids["grid_y"]
        .astype(np.int64)
    )

    final_grids = (
        final_grids
        .reset_index(drop=True)
    )

    grid_lookup = {
        (
            int(row.grid_x),
            int(row.grid_y),
        ): int(index)
        for index, row in enumerate(
            final_grids[
                [
                    "grid_x",
                    "grid_y",
                ]
            ].itertuples(
                index=False
            )
        )
    }

    log(
        f"  Final grids: "
        f"{len(final_grids):,}"
    )

    return (
        final_grids,
        grid_lookup,
    )


# ============================================================
# UGLC metadata
# ============================================================

def load_uglc_metadata() -> pd.DataFrame:
    log("Loading UGLC metadata...")

    uglc = pd.read_csv(
        UGLC_FILE
    )

    uglc["ID"] = pd.to_numeric(
        uglc["ID"],
        errors="coerce",
    )

    uglc["START DATE"] = pd.to_datetime(
        uglc["START DATE"],
        format="%Y/%m/%d",
        errors="coerce",
    )

    uglc["END DATE"] = pd.to_datetime(
        uglc["END DATE"],
        format="%Y/%m/%d",
        errors="coerce",
    )

    uglc = uglc.dropna(
        subset=["ID"]
    ).copy()

    uglc["ID"] = (
        uglc["ID"]
        .astype(np.int64)
    )

    return uglc


def unique_sorted_strings(
    series: pd.Series,
) -> str:
    values = {
        str(value)
        for value in series
        if pd.notna(value)
    }

    return ";".join(
        sorted(values)
    )


def unique_sorted_dates(
    series: pd.Series,
) -> str:
    values = {
        pd.Timestamp(value).strftime(
            "%Y-%m-%d"
        )
        for value in series
        if pd.notna(value)
    }

    return ";".join(
        sorted(values)
    )


def build_uglc_event_metadata() -> pd.DataFrame:
    """
    Build one row per final grid containing UGLC event metadata.

    A grid can contain multiple UGLC events.
    """

    log(
        "Building UGLC event metadata..."
    )

    mapping = pd.read_parquet(
        GRID_UGLC_MAPPING_FILE
    )

    if mapping.empty:
        return pd.DataFrame(
            columns=[
                "grid_x",
                "grid_y",
                "uglc_event_count",
                "uglc_event_ids",
                "uglc_event_start_dates",
                "uglc_event_end_dates",
                "uglc_event_types",
                "uglc_event_countries",
            ]
        )

    mapping["uglc_id"] = pd.to_numeric(
        mapping["uglc_id"],
        errors="coerce",
    )

    mapping = mapping.dropna(
        subset=["uglc_id"]
    ).copy()

    mapping["uglc_id"] = (
        mapping["uglc_id"]
        .astype(np.int64)
    )

    uglc = load_uglc_metadata()

    mapping = mapping.merge(
        uglc[
            [
                "ID",
                "START DATE",
                "END DATE",
                "TYPE",
                "COUNTRY",
            ]
        ],
        left_on="uglc_id",
        right_on="ID",
        how="left",
    )

    rows = []

    for (
        grid_x,
        grid_y,
    ), group in mapping.groupby(
        [
            "grid_x",
            "grid_y",
        ],
        sort=False,
    ):
        rows.append(
            {
                "grid_x": int(grid_x),
                "grid_y": int(grid_y),

                "uglc_event_count": int(
                    group["uglc_id"]
                    .nunique()
                ),

                "uglc_event_ids":
                    unique_sorted_strings(
                        group["uglc_id"]
                    ),

                "uglc_event_start_dates":
                    unique_sorted_dates(
                        group["START DATE"]
                    ),

                "uglc_event_end_dates":
                    unique_sorted_dates(
                        group["END DATE"]
                    ),

                "uglc_event_types":
                    unique_sorted_strings(
                        group["TYPE"]
                    ),

                "uglc_event_countries":
                    unique_sorted_strings(
                        group["COUNTRY"]
                    ),
            }
        )

    result = pd.DataFrame(
        rows
    )

    log(
        f"  Grids with UGLC events: "
        f"{len(result):,}"
    )

    log(
        f"  Event-grid relationships: "
        f"{len(mapping):,}"
    )

    return result


# ============================================================
# EGMS products
# ============================================================

def get_egms_csv_path(
    product_name: str,
) -> Path:
    product_path = (
        EGMS_UGLC_DATA_DIR
        / product_name
    )

    if product_path.suffix.lower() != ".zip":
        raise ValueError(
            f"Expected ZIP filename: "
            f"{product_name}"
        )

    csv_path = (
        EGMS_UGLC_DATA_DIR
        / product_path.stem
        / f"{product_path.stem}.csv"
    )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"EGMS CSV does not exist:\n"
            f"{csv_path}"
        )

    return csv_path


def discover_egms_products() -> list[str]:
    products = sorted(
        path.name
        for path in EGMS_UGLC_DATA_DIR.glob(
            "*.zip"
        )
    )

    log(
        f"EGMS products discovered: "
        f"{len(products):,}"
    )

    return products


# ============================================================
# Discover the UNION of EGMS schemas
# ============================================================

def discover_union_egms_schema(
    products: list[str],
) -> tuple[
    list[str],
    list[str],
]:
    """
    Inspect the header of every EGMS product.

    IMPORTANT:
    Different products can have different observation-date
    columns.

    We therefore construct the UNION of all date columns.

    Example:

        Product A:
            20200101
            20200107

        Product B:
            20200102
            20200108

    Final schema:

        20200101
        20200102
        20200107
        20200108
    """

    log(
        "Discovering UNION of EGMS schemas..."
    )

    static_features_found: list[str] = []
    static_feature_set: set[str] = set()

    date_columns: set[str] = set()

    for product_number, product_name in enumerate(
        products,
        start=1,
    ):
        csv_path = get_egms_csv_path(
            product_name
        )

        header = pd.read_csv(
            csv_path,
            nrows=0,
        )

        columns = [
            str(column)
            for column in header.columns
        ]

        for column in (
            STATIC_EGMS_FEATURE_COLUMNS
        ):
            if (
                column in columns
                and column not in static_feature_set
            ):
                static_feature_set.add(
                    column
                )
                static_features_found.append(
                    column
                )

        for column in columns:
            if is_date_column(column):
                date_columns.add(
                    column
                )

        if product_number % 25 == 0:
            log(
                f"  Inspected "
                f"{product_number:,}/"
                f"{len(products):,} products"
            )

    # Sort date columns chronologically.
    sorted_date_columns = sorted(
        date_columns
    )

    feature_columns = (
        static_features_found
        + sorted_date_columns
    )

    log(
        f"  Static features: "
        f"{len(static_features_found):,}"
    )

    log(
        f"  Unique date columns: "
        f"{len(sorted_date_columns):,}"
    )

    log(
        f"  TOTAL union features: "
        f"{len(feature_columns):,}"
    )

    if sorted_date_columns:
        log(
            f"  Earliest date column: "
            f"{sorted_date_columns[0]}"
        )

        log(
            f"  Latest date column: "
            f"{sorted_date_columns[-1]}"
        )

    return (
        feature_columns,
        sorted_date_columns,
    )


# ============================================================
# Mapping files
# ============================================================

def discover_mapping_files() -> list[Path]:
    mapping_files = sorted(
        POINT_GRID_MAPPING_DIR.rglob(
            "*.parquet"
        )
    )

    log(
        f"Point-grid mapping files: "
        f"{len(mapping_files):,}"
    )

    return mapping_files


# ============================================================
# Product-partitioned mapping
# ============================================================

def build_product_mapping_dataset(
    mapping_files: list[Path],
) -> None:
    """
    Partition existing point-grid mappings by EGMS product.

    This is done once.

    Mappings whose grids are no longer present in
    grid_aggregation_filtered.parquet are discarded.
    """

    marker_file = (
        PRODUCT_MAPPING_DIR
        / "_COMPLETE"
    )

    if marker_file.exists():
        log(
            "Product-partitioned mapping dataset "
            "already exists."
        )
        return

    PRODUCT_MAPPING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    log(
        "Building product-partitioned mappings..."
    )

    total_rows = 0

    for file_number, mapping_file in enumerate(
        mapping_files,
        start=1,
    ):
        log(
            f"  Mapping "
            f"{file_number:,}/"
            f"{len(mapping_files):,}: "
            f"{mapping_file.name}"
        )

        mapping = pd.read_parquet(
            mapping_file,
            columns=[
                "pid",
                "source_egms_product",
                "grid_x",
                "grid_y",
            ],
        )

        if mapping.empty:
            continue

        mapping["grid_x"] = (
            mapping["grid_x"]
            .astype(np.int64)
        )

        mapping["grid_y"] = (
            mapping["grid_y"]
            .astype(np.int64)
        )

        # Only keep grids that survived the final spatial filter.
        valid_mask = [
            (
                int(x),
                int(y),
            ) in CURRENT_GRID_LOOKUP
            for x, y in zip(
                mapping["grid_x"],
                mapping["grid_y"],
            )
        ]

        mapping = mapping.loc[
            valid_mask
        ].copy()

        if mapping.empty:
            continue

        total_rows += len(mapping)

        table = pa.Table.from_pandas(
            mapping,
            preserve_index=False,
        )

        ds.write_dataset(
            table,
            base_dir=PRODUCT_MAPPING_DIR,
            format="parquet",
            partitioning=[
                "source_egms_product"
            ],
            partitioning_flavor="hive",
            existing_data_behavior=(
                "overwrite_or_ignore"
            ),
            basename_template=(
                f"mapping_"
                f"{file_number:05d}-{{i}}.parquet"
            ),
        )

        del mapping
        del table

        cleanup_memory()

    marker_file.write_text(
        "complete\n",
        encoding="utf-8",
    )

    log(
        f"Valid mapping rows written: "
        f"{total_rows:,}"
    )


def get_product_mapping_path(
    product_name: str,
) -> Path:
    return (
        PRODUCT_MAPPING_DIR
        / (
            "source_egms_product="
            f"{product_name}"
        )
    )


def load_product_mapping(
    product_name: str,
) -> pd.DataFrame:
    """
    Load only mappings for one EGMS product.
    """

    product_path = (
        get_product_mapping_path(
            product_name
        )
    )

    if not product_path.exists():
        return pd.DataFrame(
            columns=[
                "pid",
                "source_egms_product",
                "grid_x",
                "grid_y",
            ]
        )

    mapping = pd.read_parquet(
        product_path
    )

    if mapping.empty:
        return mapping

    mapping["grid_x"] = (
        mapping["grid_x"]
        .astype(np.int64)
    )

    mapping["grid_y"] = (
        mapping["grid_y"]
        .astype(np.int64)
    )

    # Safety check.
    valid_mask = [
        (
            int(x),
            int(y),
        ) in CURRENT_GRID_LOOKUP
        for x, y in zip(
            mapping["grid_x"],
            mapping["grid_y"],
        )
    ]

    skipped = int(
        (
            ~np.asarray(
                valid_mask,
                dtype=bool,
            )
        ).sum()
    )

    if skipped:
        log(
            f"    Skipping "
            f"{skipped:,} mappings for "
            f"filtered-out grids."
        )

    mapping = mapping.loc[
        valid_mask
    ].copy()

    return mapping


# ============================================================
# EGMS chunk reader
# ============================================================

def iter_egms_chunks(
    csv_path: Path,
    required_columns: list[str],
) -> Iterator[pd.DataFrame]:
    """
    Read only the columns that ACTUALLY exist in this product.

    This is the key fix for products with different date schemas.
    """

    header = pd.read_csv(
        csv_path,
        nrows=0,
    )

    available_columns = set(
        header.columns
    )

    columns_to_read = [
        column
        for column in required_columns
        if column in available_columns
    ]

    yield from pd.read_csv(
        csv_path,
        usecols=columns_to_read,
        chunksize=EGMS_READ_CHUNK_SIZE,
        low_memory=False,
    )


# ============================================================
# Product aggregation
# ============================================================

def aggregate_one_product(
    product_name: str,
    union_feature_columns: list[str],
) -> Path | None:
    """
    Aggregate one EGMS product.

    IMPORTANT:
    Only columns actually present in this product are read.

    Missing date columns simply don't exist in the product-level
    partial result. During the final merge, their values remain
    NaN for this product's points.
    """

    partial_path = (
        PRODUCT_PARTIAL_DIR
        / (
            f"{Path(product_name).stem}.parquet"
        )
    )

    if partial_path.exists():
        log(
            f"  Partial result already exists: "
            f"{partial_path.name}"
        )
        return partial_path

    mapping = load_product_mapping(
        product_name
    )

    if mapping.empty:
        log(
            "  No relevant final-grid mappings."
        )
        return None

    csv_path = get_egms_csv_path(
        product_name
    )

    # --------------------------------------------------------
    # Determine which union features actually exist in this
    # product.
    # --------------------------------------------------------

    header = pd.read_csv(
        csv_path,
        nrows=0,
    )

    available_columns = set(
        header.columns
    )

    product_features = [
        column
        for column in union_feature_columns
        if column in available_columns
    ]

    log(
        f"  Relevant mappings: "
        f"{len(mapping):,}"
    )

    log(
        f"  Features in this product: "
        f"{len(product_features):,}"
    )

    # --------------------------------------------------------
    # PID -> grid
    # --------------------------------------------------------

    pid_to_grid = dict(
        zip(
            mapping["pid"],
            zip(
                mapping["grid_x"],
                mapping["grid_y"],
            ),
        )
    )

    del mapping
    cleanup_memory()

    # --------------------------------------------------------
    # Product-local Welford accumulators
    # --------------------------------------------------------

    grid_accumulators: dict[
        tuple[int, int],
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ],
    ] = {}

    total_points_read = 0
    relevant_points = 0

    required_columns = [
        "pid",
        *product_features,
    ]

    for chunk_number, chunk in enumerate(
        iter_egms_chunks(
            csv_path,
            required_columns,
        ),
        start=1,
    ):
        total_points_read += len(chunk)

        matching_mask = chunk[
            "pid"
        ].isin(
            pid_to_grid
        )

        if not matching_mask.any():
            del chunk
            continue

        matched = chunk.loc[
            matching_mask
        ].copy()

        relevant_points += len(
            matched
        )

        # Map PID -> grid.
        coordinates = (
            matched["pid"]
            .map(pid_to_grid)
        )

        matched["grid_x"] = [
            coordinate[0]
            for coordinate in coordinates
        ]

        matched["grid_y"] = [
            coordinate[1]
            for coordinate in coordinates
        ]

        # ----------------------------------------------------
        # Aggregate each grid in this chunk.
        # ----------------------------------------------------

        for (
            grid_x,
            grid_y,
        ), group in matched.groupby(
            [
                "grid_x",
                "grid_y",
            ],
            sort=False,
        ):
            key = (
                int(grid_x),
                int(grid_y),
            )

            if key not in grid_accumulators:
                n_features = len(
                    product_features
                )

                grid_accumulators[key] = (
                    np.zeros(
                        n_features,
                        dtype=np.int64,
                    ),
                    np.zeros(
                        n_features,
                        dtype=np.float64,
                    ),
                    np.zeros(
                        n_features,
                        dtype=np.float64,
                    ),
                )

            counts, means, m2 = (
                grid_accumulators[key]
            )

            values = group[
                product_features
            ].to_numpy(
                dtype=np.float64
            )

            # ------------------------------------------------
            # Welford update.
            # ------------------------------------------------

            for feature_index in range(
                len(product_features)
            ):
                feature_values = (
                    values[
                        :,
                        feature_index,
                    ]
                )

                valid_values = (
                    feature_values[
                        np.isfinite(
                            feature_values
                        )
                    ]
                )

                if len(valid_values) == 0:
                    continue

                chunk_count = len(
                    valid_values
                )

                chunk_mean = float(
                    valid_values.mean()
                )

                if chunk_count > 1:
                    chunk_m2 = float(
                        np.sum(
                            (
                                valid_values
                                - chunk_mean
                            )
                            ** 2
                        )
                    )
                else:
                    chunk_m2 = 0.0

                old_count = int(
                    counts[
                        feature_index
                    ]
                )

                if old_count == 0:
                    counts[
                        feature_index
                    ] = chunk_count

                    means[
                        feature_index
                    ] = chunk_mean

                    m2[
                        feature_index
                    ] = chunk_m2

                    continue

                old_mean = means[
                    feature_index
                ]

                old_m2 = m2[
                    feature_index
                ]

                total_count = (
                    old_count
                    + chunk_count
                )

                delta = (
                    chunk_mean
                    - old_mean
                )

                combined_mean = (
                    old_mean
                    + (
                        delta
                        * chunk_count
                        / total_count
                    )
                )

                combined_m2 = (
                    old_m2
                    + chunk_m2
                    + (
                        delta**2
                        * old_count
                        * chunk_count
                        / total_count
                    )
                )

                counts[
                    feature_index
                ] = total_count

                means[
                    feature_index
                ] = combined_mean

                m2[
                    feature_index
                ] = combined_m2

        del matched
        del chunk

        if chunk_number % 10 == 0:
            log(
                f"    Chunk "
                f"{chunk_number:,}: "
                f"{total_points_read:,} read, "
                f"{relevant_points:,} relevant"
            )

        cleanup_memory()

    log(
        f"  Product points read: "
        f"{total_points_read:,}"
    )

    log(
        f"  Relevant points: "
        f"{relevant_points:,}"
    )

    log(
        f"  Grids represented: "
        f"{len(grid_accumulators):,}"
    )

    if not grid_accumulators:
        return None

    # --------------------------------------------------------
    # Convert Welford state to DataFrame.
    #
    # IMPORTANT:
    # Only features existing in THIS product are written.
    # --------------------------------------------------------

    rows = []

    for (
        grid_x,
        grid_y,
    ), (
        counts,
        means,
        m2,
    ) in grid_accumulators.items():

        row: dict[str, object] = {
            "grid_x": grid_x,
            "grid_y": grid_y,
        }

        for feature_index, feature in enumerate(
            product_features
        ):
            count = int(
                counts[
                    feature_index
                ]
            )

            row[
                f"count_{feature}"
            ] = count

            if count == 0:
                row[
                    f"mean_{feature}"
                ] = np.nan

                row[
                    f"M2_{feature}"
                ] = np.nan

            else:
                row[
                    f"mean_{feature}"
                ] = means[
                    feature_index
                ]

                row[
                    f"M2_{feature}"
                ] = m2[
                    feature_index
                ]

        rows.append(row)

    result = pd.DataFrame(
        rows
    )

    partial_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_parquet(
        partial_path,
        index=False,
    )

    log(
        f"  Wrote partial result: "
        f"{partial_path.name}"
    )

    del grid_accumulators
    del result

    cleanup_memory()

    return partial_path


# ============================================================
# Final merge
# ============================================================

def merge_feature_block(
    partial_files: list[Path],
    feature_block: list[str],
    final_grids: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge a small block of features across all product partials.

    This avoids allocating a giant accumulator for all ~1,800+
    possible date columns simultaneously.
    """

    n_grids = len(
        final_grids
    )

    n_features = len(
        feature_block
    )

    grid_lookup = (
        CURRENT_GRID_LOOKUP
    )

    counts = np.zeros(
        (
            n_grids,
            n_features,
        ),
        dtype=np.int64,
    )

    means = np.zeros(
        (
            n_grids,
            n_features,
        ),
        dtype=np.float64,
    )

    m2 = np.zeros(
        (
            n_grids,
            n_features,
        ),
        dtype=np.float64,
    )

    # --------------------------------------------------------
    # Read each product partial ONCE for this feature block.
    # --------------------------------------------------------

    columns_to_read = [
        "grid_x",
        "grid_y",
    ]

    for feature in feature_block:
        columns_to_read.extend(
            [
                f"count_{feature}",
                f"mean_{feature}",
                f"M2_{feature}",
            ]
        )

    for file_number, partial_file in enumerate(
        partial_files,
        start=1,
    ):
        # A product may not contain all requested features.
        # Therefore we first inspect its columns.
        available_columns = set(
            pd.read_parquet(
                partial_file,
                engine="pyarrow",
            ).columns
        )

        actual_columns = [
            column
            for column in columns_to_read
            if column in available_columns
        ]

        # At minimum we need grid coordinates.
        if (
            "grid_x" not in actual_columns
            or "grid_y" not in actual_columns
        ):
            continue

        partial = pd.read_parquet(
            partial_file,
            columns=actual_columns,
        )

        if partial.empty:
            del partial
            continue

        for row in partial.itertuples(
            index=False
        ):
            grid_key = (
                int(row.grid_x),
                int(row.grid_y),
            )

            grid_index = grid_lookup.get(
                grid_key
            )

            if grid_index is None:
                continue

            for feature_index, feature in enumerate(
                feature_block
            ):
                count_column = (
                    f"count_{feature}"
                )

                mean_column = (
                    f"mean_{feature}"
                )

                m2_column = (
                    f"M2_{feature}"
                )

                if (
                    count_column
                    not in partial.columns
                ):
                    continue

                new_count = getattr(
                    row,
                    count_column,
                )

                if pd.isna(new_count):
                    continue

                new_count = int(
                    new_count
                )

                if new_count == 0:
                    continue

                new_mean = float(
                    getattr(
                        row,
                        mean_column,
                    )
                )

                new_m2 = float(
                    getattr(
                        row,
                        m2_column,
                    )
                )

                old_count = int(
                    counts[
                        grid_index,
                        feature_index,
                    ]
                )

                if old_count == 0:
                    counts[
                        grid_index,
                        feature_index,
                    ] = new_count

                    means[
                        grid_index,
                        feature_index,
                    ] = new_mean

                    m2[
                        grid_index,
                        feature_index,
                    ] = new_m2

                    continue

                old_mean = means[
                    grid_index,
                    feature_index,
                ]

                old_m2 = m2[
                    grid_index,
                    feature_index,
                ]

                total_count = (
                    old_count
                    + new_count
                )

                delta = (
                    new_mean
                    - old_mean
                )

                combined_mean = (
                    old_mean
                    + (
                        delta
                        * new_count
                        / total_count
                    )
                )

                combined_m2 = (
                    old_m2
                    + new_m2
                    + (
                        delta**2
                        * old_count
                        * new_count
                        / total_count
                    )
                )

                counts[
                    grid_index,
                    feature_index,
                ] = total_count

                means[
                    grid_index,
                    feature_index,
                ] = combined_mean

                m2[
                    grid_index,
                    feature_index,
                ] = combined_m2

        del partial
        cleanup_memory()

    # --------------------------------------------------------
    # Build result block.
    # --------------------------------------------------------

    result = pd.DataFrame(
        {
            "grid_x": final_grids[
                "grid_x"
            ].to_numpy(),
            "grid_y": final_grids[
                "grid_y"
            ].to_numpy(),
        }
    )

    for feature_index, feature in enumerate(
        feature_block
    ):
        feature_counts = counts[
            :,
            feature_index,
        ]

        feature_means = means[
            :,
            feature_index,
        ]

        feature_m2 = m2[
            :,
            feature_index,
        ]

        mean_output = np.full(
            n_grids,
            np.nan,
            dtype=np.float64,
        )

        std_output = np.full(
            n_grids,
            np.nan,
            dtype=np.float64,
        )

        valid = (
            feature_counts > 0
        )

        mean_output[
            valid
        ] = feature_means[
            valid
        ]

        valid_std = (
            feature_counts > 1
        )

        std_output[
            valid_std
        ] = np.sqrt(
            feature_m2[
                valid_std
            ]
            / (
                feature_counts[
                    valid_std
                ]
                - 1
            )
        )

        result[
            f"mean_{feature}"
        ] = mean_output

        result[
            f"std_{feature}"
        ] = std_output

    del counts
    del means
    del m2

    cleanup_memory()

    return result


def merge_all_product_partials(
    partial_files: list[Path],
    feature_columns: list[str],
    final_grids: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge all product-level results.

    Features are processed in small blocks to prevent a huge
    all-feature accumulator from consuming most of RAM.
    """

    log(
        "Starting final feature-block merge..."
    )

    result = final_grids.copy()

    total_blocks = int(
        math.ceil(
            len(feature_columns)
            / FINAL_MERGE_FEATURE_BLOCK_SIZE
        )
    )

    for block_number, start in enumerate(
        range(
            0,
            len(feature_columns),
            FINAL_MERGE_FEATURE_BLOCK_SIZE,
        ),
        start=1,
    ):
        feature_block = feature_columns[
            start:
            start
            + FINAL_MERGE_FEATURE_BLOCK_SIZE
        ]

        log(
            f"  Feature block "
            f"{block_number:,}/"
            f"{total_blocks:,}: "
            f"{len(feature_block):,} features"
        )

        block_result = merge_feature_block(
            partial_files=partial_files,
            feature_block=feature_block,
            final_grids=final_grids,
        )

        # Remove grid coordinates from block_result;
        # they are already in result.
        block_result = block_result.drop(
            columns=[
                "grid_x",
                "grid_y",
            ]
        )

        result = pd.concat(
            [
                result,
                block_result,
            ],
            axis=1,
        )

        del block_result
        cleanup_memory()

    return result


# ============================================================
# Main
# ============================================================

def main() -> None:
    global CURRENT_GRID_LOOKUP

    print()
    print("=" * 70)
    print("FINAL GRID EGMS AGGREGATION")
    print("=" * 70)
    print()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Final grids
    # --------------------------------------------------------

    final_grids, grid_lookup = (
        load_final_grids()
    )

    CURRENT_GRID_LOOKUP = (
        grid_lookup
    )

    # --------------------------------------------------------
    # 2. UGLC event metadata
    # --------------------------------------------------------

    uglc_metadata = (
        build_uglc_event_metadata()
    )

    final_grids = final_grids.merge(
        uglc_metadata,
        on=[
            "grid_x",
            "grid_y",
        ],
        how="left",
    )

    final_grids[
        "uglc_event_count"
    ] = (
        final_grids[
            "uglc_event_count"
        ]
        .fillna(0)
        .astype(np.int64)
    )

    # Empty metadata for non-landslide grids.
    metadata_string_columns = [
        "uglc_event_ids",
        "uglc_event_start_dates",
        "uglc_event_end_dates",
        "uglc_event_types",
        "uglc_event_countries",
    ]

    for column in metadata_string_columns:
        if column in final_grids.columns:
            final_grids[
                column
            ] = final_grids[
                column
            ].fillna("")

    # --------------------------------------------------------
    # 3. Products
    # --------------------------------------------------------

    products = (
        discover_egms_products()
    )

    if not products:
        raise RuntimeError(
            "No EGMS products found."
        )

    # --------------------------------------------------------
    # 4. Mapping files
    # --------------------------------------------------------

    mapping_files = (
        discover_mapping_files()
    )

    # --------------------------------------------------------
    # 5. Product-partitioned mapping
    # --------------------------------------------------------

    build_product_mapping_dataset(
        mapping_files
    )

    # --------------------------------------------------------
    # 6. Discover UNION schema
    # --------------------------------------------------------

    (
        feature_columns,
        date_columns,
    ) = discover_union_egms_schema(
        products
    )

    log(
        f"Final EGMS feature count: "
        f"{len(feature_columns):,}"
    )

    # --------------------------------------------------------
    # 7. Aggregate products
    # --------------------------------------------------------

    PRODUCT_PARTIAL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    partial_files = []

    for product_number, product_name in enumerate(
        products,
        start=1,
    ):
        print()

        log(
            f"PRODUCT "
            f"{product_number:,}/"
            f"{len(products):,}: "
            f"{product_name}"
        )

        try:
            partial_path = (
                aggregate_one_product(
                    product_name=product_name,
                    union_feature_columns=(
                        feature_columns
                    ),
                )
            )

            if partial_path is not None:
                partial_files.append(
                    partial_path
                )

        except Exception as exc:
            print()
            print(
                "ERROR processing product:"
            )
            print(
                f"  {product_name}"
            )
            print(
                f"  {type(exc).__name__}: "
                f"{exc}"
            )
            print()

            raise

        cleanup_memory()

    # --------------------------------------------------------
    # 8. Collect existing partials
    # --------------------------------------------------------

    # Important for restartability:
    # don't rely solely on the current run's list.
    partial_files = sorted(
        PRODUCT_PARTIAL_DIR.glob(
            "*.parquet"
        )
    )

    log(
        f"Product partial files available: "
        f"{len(partial_files):,}"
    )

    if not partial_files:
        raise RuntimeError(
            "No product-level partial results "
            "were generated."
        )

    # --------------------------------------------------------
    # 9. Final merge
    # --------------------------------------------------------

    final_df = (
        merge_all_product_partials(
            partial_files=partial_files,
            feature_columns=feature_columns,
            final_grids=final_grids,
        )
    )

    # --------------------------------------------------------
    # 10. Save
    # --------------------------------------------------------

    log(
        "Saving final grid dataset..."
    )

    final_df.to_parquet(
        FINAL_OUTPUT_FILE,
        index=False,
    )

    log(
        "Final file:"
    )

    log(
        f"  {FINAL_OUTPUT_FILE}"
    )

    log(
        f"Rows: "
        f"{len(final_df):,}"
    )

    log(
        f"Columns: "
        f"{len(final_df.columns):,}"
    )

    print()
    print("=" * 70)
    print("FINAL AGGREGATION COMPLETE")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()