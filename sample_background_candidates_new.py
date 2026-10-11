from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile
from typing import Iterator

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.spatial import KDTree
from typing import Literal
import current_data_details


# ============================================================
# Configuration
# ============================================================


LEVEL: Literal["L2A", "L2B", "L3"] = current_data_details.LEVEL

UGLC_POINT_FILE_PATH = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "delimiter_fixed_data"
    / "UGLC"
    / "All_Times_Final_UGLC_point.csv"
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

ELSUS_SUSCEPTIBILITY_PATH = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "downloaded_data"
    / "ELSUS"
    / "elsus_v2.tif_"
    / "elsus_v2.tif"
)

OUTPUT_DIR = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "processed_data"
    / LEVEL
    / "background_new"
)

OUTPUT_FILE_PATH = (
    OUTPUT_DIR
    / "background_candidates.csv"
)


# ------------------------------------------------------------
# EGMS
# ------------------------------------------------------------

EGMS_READ_CHUNK_SIZE = 200_000

BACKGROUND_BUFFER_METERS = 1000.0

EGMS_REQUIRED_COLUMNS = [
    "pid",
    "latitude",
    "longitude",
]


# ------------------------------------------------------------
# ELSUS
# ------------------------------------------------------------

ELSUS_SUSCEPTIBILITY_CLASSES = {
    0: "No data",
    1: "Very low",
    2: "Low",
    3: "Moderate",
    4: "High",
    5: "Very high",
}


# For the first version we exclude high and very-high
# susceptibility.

ALLOWED_ELSUS_CLASSES = {
    0, 1, 2, 3, 4, 5
}


# ------------------------------------------------------------
# UGLC reliability → spatial uncertainty radius
# ------------------------------------------------------------

RELIABILITY_TO_RADIUS_METERS: dict[int, float] = {
    1: 100.0,
    2: 100.0,
    3: 250.0,
    4: 250.0,
    5: 500.0,
    6: 500.0,
    7: 1000.0,
    8: 1000.0,
    9: 5000.0
}


# ============================================================
# EGMS reading
# ============================================================

def get_egms_data_path(
    zip_name: str,
    egms_data_dir: Path,
) -> Path:
    """
    Resolve an EGMS ZIP name to its extracted CSV if available,
    otherwise return the ZIP path.
    """

    zip_path = egms_data_dir / zip_name

    csv_name = zip_path.stem + ".csv"
    csv_path = egms_data_dir / zip_path.stem / csv_name

    if csv_path.exists():
        return csv_path

    if zip_path.exists():
        return zip_path

    raise FileNotFoundError(
        f"Neither extracted CSV nor ZIP exists for: {zip_name}"
    )


def iter_egms_points(
    data_path: Path,
    required_columns: list[str],
    chunk_size: int = EGMS_READ_CHUNK_SIZE,
) -> Iterator[pd.DataFrame]:
    """
    Read EGMS measurement points in chunks.

    Only the requested columns are loaded.
    """

    if data_path.suffix.lower() == ".csv":

        yield from pd.read_csv(
            data_path,
            usecols=required_columns,
            chunksize=chunk_size,
        )

        return

    if data_path.suffix.lower() == ".zip":

        with ZipFile(data_path, "r") as zip_file:

            csv_files = [
                name
                for name in zip_file.namelist()
                if name.lower().endswith(".csv")
            ]

            if not csv_files:
                raise ValueError(
                    f"No CSV file found inside {data_path}"
                )

            csv_file = csv_files[0]

            with zip_file.open(csv_file) as file:

                yield from pd.read_csv(
                    file,
                    usecols=required_columns,
                    chunksize=chunk_size,
                )

        return

    raise ValueError(
        f"Unsupported EGMS data file: {data_path}"
    )


# ============================================================
# UGLC
# ============================================================

def load_uglc_data() -> pd.DataFrame:
    """
    Load UGLC points and prepare the fields needed for
    background exclusion.
    """

    uglc_data = pd.read_csv(
        UGLC_POINT_FILE_PATH,
    )

    uglc_data["ID"] = pd.to_numeric(
        uglc_data["ID"],
        errors="coerce",
    )

    uglc_data["RELIABILITY"] = pd.to_numeric(
        uglc_data["RELIABILITY"],
        errors="coerce",
    )

    uglc_data["latitude"] = pd.to_numeric(
        uglc_data["latitude"],
        errors="coerce",
    )

    uglc_data["longitude"] = pd.to_numeric(
        uglc_data["longitude"],
        errors="coerce",
    )

    uglc_data["radius_meters"] = uglc_data[
        "RELIABILITY"
    ].map(RELIABILITY_TO_RADIUS_METERS)

    uglc_data = uglc_data.dropna(
        subset=[
            "ID",
            "latitude",
            "longitude",
            "radius_meters",
        ]
    ).copy()

    return uglc_data


# ============================================================
# Coordinate transformation
# ============================================================

def create_wgs84_to_elsus_transformer(
    elsus_crs,
) -> Transformer:
    """
    Create a WGS84 → ELSUS CRS transformer.

    ELSUS v2 uses EPSG:3035.
    """

    return Transformer.from_crs(
        "EPSG:4326",
        elsus_crs,
        always_xy=True,
    )


# ============================================================
# UGLC spatial index
# ============================================================

def create_uglc_spatial_index(
    uglc_data: pd.DataFrame,
) -> tuple[KDTree, np.ndarray, np.ndarray]:
    """
    Create a spatial index of UGLC locations in EPSG:3035.

    Returns:
        tree:
            KD-tree containing UGLC coordinates.

        uglc_coordinates:
            Array containing projected UGLC coordinates.

        uglc_radii:
            Radius corresponding to each UGLC coordinate.
    """

    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:3035",
        always_xy=True,
    )

    x, y = transformer.transform(
        uglc_data["longitude"].to_numpy(),
        uglc_data["latitude"].to_numpy(),
    )

    coordinates = np.column_stack(
        [x, y]
    )

    tree = KDTree(coordinates)

    radii = uglc_data[
        "radius_meters"
    ].to_numpy()

    return tree, coordinates, radii


def find_candidates_outside_uglc_buffers(
    candidate_coordinates: np.ndarray,
    uglc_tree: KDTree,
    uglc_coordinates: np.ndarray,
    uglc_radii: np.ndarray,
    additional_buffer_meters: float,
) -> np.ndarray:
    """
    Return a boolean mask indicating which candidate points
    are outside every UGLC exclusion buffer.

    Each UGLC point has its own spatial uncertainty radius.
    An additional fixed buffer is added to that radius for
    background-candidate sampling.

    The maximum effective radius is used for the initial
    KD-tree search, followed by an exact distance comparison
    using the individual effective radius of each UGLC point.
    """

    effective_radii = (
        uglc_radii
        + additional_buffer_meters
    )

    maximum_effective_radius = float(
        np.max(effective_radii)
    )

    valid_mask = np.ones(
        len(candidate_coordinates),
        dtype=bool,
    )

    nearby_indices = uglc_tree.query_ball_point(
        candidate_coordinates,
        r=maximum_effective_radius,
    )

    for candidate_index, nearby_uglc_indices in enumerate(
        nearby_indices
    ):

        if not nearby_uglc_indices:
            continue

        candidate = candidate_coordinates[
            candidate_index
        ]

        nearby_uglc_coordinates = uglc_coordinates[
            nearby_uglc_indices
        ]

        distances = np.sqrt(
            np.sum(
                (
                    nearby_uglc_coordinates
                    - candidate
                ) ** 2,
                axis=1,
            )
        )

        nearby_effective_radii = effective_radii[
            nearby_uglc_indices
        ]

        if np.any(
            distances <= nearby_effective_radii
        ):
            valid_mask[candidate_index] = False

    return valid_mask

# ============================================================
# ELSUS
# ============================================================

def sample_elsus_values(
    raster,
    longitude: np.ndarray,
    latitude: np.ndarray,
    transformer: Transformer,
) -> np.ndarray:
    """
    Extract ELSUS susceptibility classes for WGS84 points.
    """

    x, y = transformer.transform(
        longitude,
        latitude,
    )

    coordinates = list(
        zip(x, y)
    )

    values = np.array(
        [
            sample[0]
            for sample in raster.sample(coordinates)
        ]
    )

    if raster.nodata is not None:
        if np.isnan(raster.nodata):
            values[np.isnan(values)] = 0
        else:
            values[values == raster.nodata] = 0

    return values


# ============================================================
# Candidate processing
# ============================================================

def process_egms_file(
    data_path: Path,
    uglc_tree: KDTree,
    uglc_coordinates: np.ndarray,
    uglc_radii: np.ndarray,
    elsus_raster,
    elsus_transformer: Transformer,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Process one EGMS product and return background candidates.

    Candidates are filtered in this order:

        EGMS point
            ↓
        outside all UGLC buffers
            ↓
        ELSUS available
            ↓
        acceptable ELSUS susceptibility
    """

    accepted_chunks: list[pd.DataFrame] = []

    statistics = {
        "egms_points": 0,
        "inside_uglc_buffer": 0,
        "outside_uglc_buffer": 0,
        "elsus_no_data": 0,
        "elsus_filtered": 0,
        "accepted": 0,
    }

    for chunk in iter_egms_points(
        data_path,
        EGMS_REQUIRED_COLUMNS,
    ):

        statistics["egms_points"] += len(chunk)

        chunk = chunk.dropna(
            subset=[
                "pid",
                "latitude",
                "longitude",
            ]
        ).copy()

        if chunk.empty:
            continue

        # ----------------------------------------------------
        # Project EGMS coordinates to ETRS89 / LAEA Europe
        # (EPSG:3035), matching ELSUS.
        # ----------------------------------------------------

        candidate_x, candidate_y = (
            elsus_transformer.transform(
                chunk["longitude"].to_numpy(),
                chunk["latitude"].to_numpy(),
            )
        )

        candidate_coordinates = np.column_stack(
            [candidate_x, candidate_y]
        )

        # ----------------------------------------------------
        # UGLC buffer exclusion
        # ----------------------------------------------------

        outside_uglc_mask = (
            find_candidates_outside_uglc_buffers(
                candidate_coordinates=candidate_coordinates,
                uglc_tree=uglc_tree,
                uglc_coordinates=uglc_coordinates,
                uglc_radii=uglc_radii,
                additional_buffer_meters=BACKGROUND_BUFFER_METERS,
            )
        )

        statistics["inside_uglc_buffer"] += int(
            (~outside_uglc_mask).sum()
        )

        statistics["outside_uglc_buffer"] += int(
            outside_uglc_mask.sum()
        )

        chunk = chunk.loc[
            outside_uglc_mask
        ].copy()

        if chunk.empty:
            continue

        # ----------------------------------------------------
        # ELSUS
        # ----------------------------------------------------

        elsus_values = sample_elsus_values(
            raster=elsus_raster,
            longitude=chunk["longitude"].to_numpy(),
            latitude=chunk["latitude"].to_numpy(),
            transformer=elsus_transformer,
        )

        chunk["elsus_class"] = elsus_values

        chunk["elsus_susceptibility"] = (
            chunk["elsus_class"]
            .map(ELSUS_SUSCEPTIBILITY_CLASSES)
        )

        no_data_mask = (
            chunk["elsus_class"] == 0
        )

        statistics["elsus_no_data"] += int(
            no_data_mask.sum()
        )

        chunk = chunk.loc[
            ~no_data_mask
        ].copy()

        if chunk.empty:
            continue

        # ----------------------------------------------------
        # Remove high / very-high susceptibility
        # ----------------------------------------------------

        elsus_filtered_mask = (
            ~chunk["elsus_class"].isin(
                ALLOWED_ELSUS_CLASSES
            )
        )

        statistics["elsus_filtered"] += int(
            elsus_filtered_mask.sum()
        )

        chunk = chunk.loc[
            ~elsus_filtered_mask
        ].copy()

        if chunk.empty:
            continue

        statistics["accepted"] += len(chunk)

        accepted_chunks.append(
            chunk
        )

    if not accepted_chunks:
        return (
            pd.DataFrame(
                columns=[
                    *EGMS_REQUIRED_COLUMNS,
                    "elsus_class",
                    "elsus_susceptibility",
                ]
            ),
            statistics,
        )

    candidates = pd.concat(
        accepted_chunks,
        ignore_index=True,
    )

    return candidates, statistics


# ============================================================
# Main
# ============================================================

def main() -> None:
    print("Loading UGLC data...")
    uglc_data = load_uglc_data()

    print(f"UGLC records loaded: {len(uglc_data):,}")

    # ------------------------------------------------------------
    # Create spatial index for all UGLC uncertainty buffers
    # ------------------------------------------------------------

    print("Creating UGLC spatial index...")

    uglc_tree, uglc_coordinates, uglc_radii = (
        create_uglc_spatial_index(uglc_data)
    )

    # ------------------------------------------------------------
    # Prepare ELSUS
    # ------------------------------------------------------------

    print("Opening ELSUS susceptibility raster...")

    elsus_raster = rasterio.open(ELSUS_SUSCEPTIBILITY_PATH)

    print(f"ELSUS CRS: {elsus_raster.crs}")
    print(f"ELSUS resolution: {elsus_raster.res}")

    elsus_transformer = create_wgs84_to_elsus_transformer(
        elsus_raster.crs
    )

    # ------------------------------------------------------------
    # Load UGLC → EGMS product mapping
    # ------------------------------------------------------------

    mapping_path = (
        EGMS_DATA_DIR / "uglc_egms_product_mapping.csv"
    )

    print()
    print("Loading UGLC → EGMS product mapping...")
    print(f"Mapping: {mapping_path}")

    uglc_egms_mapping = pd.read_csv(mapping_path)

    mapped_zip_names = (
        uglc_egms_mapping["egms_zip_name"]
        .dropna()
        .drop_duplicates()
        .tolist()
    )

    print(
        f"Unique EGMS products in mapping: "
        f"{len(mapped_zip_names):,}"
    )
    
    BACKGROUND_INTERMEDIATE_DIR = (
        OUTPUT_DIR / "individual_products"
    )

    # ------------------------------------------------------------
    # Prepare output directory
    # ------------------------------------------------------------

    BACKGROUND_INTERMEDIATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------
    # Process each EGMS product independently
    # ------------------------------------------------------------

    total_statistics = {
        "egms_points": 0,
        "inside_uglc_buffer": 0,
        "outside_uglc_buffer": 0,
        "elsus_no_data": 0,
        "elsus_filtered": 0,
        "accepted": 0,
    }

    processed_products = 0
    skipped_products = 0

    print()
    print("=" * 70)
    print("Processing EGMS products")
    print("=" * 70)

    for product_number, zip_name in enumerate(
        mapped_zip_names,
        start=1,
    ):
        output_file_name = (
            f"{Path(zip_name).stem}.csv"
        )

        intermediate_output_path = (
            BACKGROUND_INTERMEDIATE_DIR
            / output_file_name
        )

        print()
        print(
            f"[{product_number}/{len(mapped_zip_names)}] "
            f"{zip_name}"
        )

        # --------------------------------------------------------
        # Restartability
        # --------------------------------------------------------

        if intermediate_output_path.exists():
            print(
                "  Already processed — skipping."
            )

            skipped_products += 1
            continue

        # --------------------------------------------------------
        # Find extracted CSV
        # --------------------------------------------------------

        try:
            data_path = get_egms_data_path(
                zip_name=zip_name,
                egms_data_dir=EGMS_UGLC_DATA_DIR,
            )
        except FileNotFoundError as error:
            print(f"  ERROR: {error}")
            continue

        # --------------------------------------------------------
        # Process product
        # --------------------------------------------------------

        candidates, statistics = process_egms_file(
            data_path=data_path,
            uglc_tree=uglc_tree,
            uglc_coordinates=uglc_coordinates,
            uglc_radii=uglc_radii,
            elsus_raster=elsus_raster,
            elsus_transformer=elsus_transformer,
        )

        # --------------------------------------------------------
        # Update aggregate statistics
        # --------------------------------------------------------

        for key in total_statistics:
            total_statistics[key] += statistics[key]

        processed_products += 1

        # --------------------------------------------------------
        # Save this product's candidates immediately
        # --------------------------------------------------------

        if not candidates.empty:
            candidates["source_egms_product"] = zip_name

            candidates.to_csv(
                intermediate_output_path,
                index=False,
            )

            print(
                f"  Saved candidates: "
                f"{len(candidates):,}"
            )
            print(
                f"  Output: "
                f"{intermediate_output_path}"
            )

        else:
            # Create an empty file so that the product is still
            # considered processed on a future restart.
            candidates.to_csv(
                intermediate_output_path,
                index=False,
            )

            print("  No background candidates found.")

    # ------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------

    elsus_raster.close()

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------

    print()
    print("=" * 70)
    print("BACKGROUND CANDIDATE PROCESSING COMPLETE")
    print("=" * 70)

    print(
        f"Products processed: "
        f"{processed_products:,}"
    )

    print(
        f"Products skipped: "
        f"{skipped_products:,}"
    )

    print()
    print("Current-run statistics:")

    for key, value in total_statistics.items():
        print(
            f"  {key}: {value:,}"
        )

    print()
    print(
        f"Individual results saved to:\n"
        f"  {BACKGROUND_INTERMEDIATE_DIR}"
    )


if __name__ == "__main__":
    main()