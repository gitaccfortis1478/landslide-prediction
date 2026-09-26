# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %%
import math
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd

from pyproj import CRS, Transformer
from shapely.geometry import Point, Polygon

from pathlib import Path

from typing import Any, Optional


# %%
def get_current_file_parent_dir() -> Path:
    """Returns the directory of the running .py file or .ipynb notebook."""
    try:
        # If __file__ exists, we are running as a standard script (.py)
        return Path(__file__).resolve().parent
    except NameError:
        # If __file__ throws a NameError, we are in a Jupyter environment (.ipynb)
        # In Jupyter, Path.cwd() reliably targets the notebook's directory by default
        return Path.cwd()


# %%
CURRENT_FILE_PARENT_DIR = get_current_file_parent_dir()

# %%
PROJECT_ROOT = CURRENT_FILE_PARENT_DIR

# %%
EGMS_DATA_DIR = PROJECT_ROOT / "data" / "downloaded_data" / "EGMS"

# %%
EGMS_UGLC_DATA_DIR = EGMS_DATA_DIR / "EGMS_UGLC_Points"

# %%
FINAL_UGLC_POINT_FILE_PATH = PROJECT_ROOT / "data" / "delimiter_fixed_data" / "UGLC" / "Final_UGLC_point.csv"


# %%
def get_egms_data_path(
    zip_name: str,
    egms_data_dir: Path,
) -> Path:
    """
    Return the extracted EGMS CSV path if it exists.

    If the CSV does not exist but the ZIP does, return the ZIP path
    so that the caller can fall back to reading from the ZIP.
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


# %%
def read_egms_points(
    data_path: Path,
) -> pd.DataFrame:
    """
    Read an EGMS CSV directly, or read the CSV contained inside
    an EGMS ZIP file.
    """

    if data_path.suffix.lower() == ".csv":
        return pd.read_csv(data_path)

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
                return pd.read_csv(file)

    raise ValueError(
        f"Unsupported EGMS data file: {data_path}"
    )


# %%
def add_distance_from_uglc(
    egms_data: pd.DataFrame,
    longitude: float,
    latitude: float,
) -> pd.DataFrame:
    """
    Add distance_from_uglc in meters to an EGMS dataframe.
    """

    egms_data = egms_data.copy()

    normalized_lon = (longitude + 180) % 360 - 180
    utm_zone = int((normalized_lon + 180) // 6) + 1

    if latitude >= 0:
        epsg_code = 32600 + utm_zone
    else:
        epsg_code = 32700 + utm_zone

    utm_crs = CRS.from_epsg(epsg_code)

    transformer = Transformer.from_crs(
        "EPSG:4326",
        utm_crs,
        always_xy=True,
    )

    uglc_x, uglc_y = transformer.transform(
        longitude,
        latitude,
    )

    egms_x, egms_y = transformer.transform(
        egms_data["longitude"].to_numpy(),
        egms_data["latitude"].to_numpy(),
    )

    egms_data["distance_from_uglc"] = (
        (egms_x - uglc_x) ** 2
        + (egms_y - uglc_y) ** 2
    ) ** 0.5

    return egms_data


# %%
# EGMS_READ_CHUNK_SIZE = 50000
EGMS_READ_CHUNK_SIZE = 100000


# %%
def iter_egms_points(
    data_path: Path,
    required_columns: list[str],
    chunk_size: int = EGMS_READ_CHUNK_SIZE,
):
    """
    Read an EGMS CSV file in chunks.

    Only the requested columns are loaded into memory.

    Yields:
        pandas.DataFrame: One chunk of EGMS measurement points.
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


# %%
def sample_egms_points_for_all_uglc(
    uglc_point_data: pd.DataFrame,
    uglc_egms_mapping: pd.DataFrame,
    egms_data_dir: Path,
) -> pd.DataFrame:
    """
    Collect EGMS measurement points associated with all UGLC records.

    Each EGMS point is retained separately for each UGLC event it is
    associated with.

    Only EGMS points inside the UGLC reliability radius are retained.

    EGMS products are read in configurable chunks so that entire
    products do not need to be loaded into memory.
    """

    all_samples: list[pd.DataFrame] = []

    total_uglc = len(uglc_point_data)

    for position, (uglc_id, uglc_record) in enumerate(
        uglc_point_data.iterrows(),
        start=1,
    ):
        print(
            f"Processing UGLC record "
            f"{position}/{total_uglc}..."
        )

        # --------------------------------------------------------
        # UGLC information
        # --------------------------------------------------------

        reliability = uglc_record["RELIABILITY"]

        radius_meters = get_reliability_radius_meters(
            int(reliability)
        )

        if radius_meters is None:
            print(
                f"  Skipping UGLC ID {uglc_id}: "
                f"unsupported reliability {reliability}"
            )
            continue

        longitude = float(uglc_record["longitude"])
        latitude = float(uglc_record["latitude"])

        # --------------------------------------------------------
        # Find EGMS products mapped to this UGLC event
        # --------------------------------------------------------

        if uglc_id not in uglc_egms_mapping.index:
            continue

        mapped_zip_names = uglc_egms_mapping.loc[
            uglc_id,
            "egms_zip_name",
        ]

        if isinstance(mapped_zip_names, str):
            mapped_zip_names = [mapped_zip_names]
        else:
            mapped_zip_names = (
                mapped_zip_names
                .unique()
                .tolist()
            )

        if not mapped_zip_names:
            continue

        uglc_samples: list[pd.DataFrame] = []

        # --------------------------------------------------------
        # Calculate approximate geographic search bounds
        # --------------------------------------------------------

        lat_radius = (
            radius_meters
            / METERS_PER_DEGREE_LATITUDE
        )

        lon_radius = (
            radius_meters
            / (
                METERS_PER_DEGREE_LATITUDE
                * max(
                    abs(math.cos(math.radians(latitude))),
                    0.01,
                )
            )
        )

        min_latitude = latitude - lat_radius
        max_latitude = latitude + lat_radius

        min_longitude = longitude - lon_radius
        max_longitude = longitude + lon_radius

        # --------------------------------------------------------
        # Process each mapped EGMS product
        # --------------------------------------------------------

        for zip_name in mapped_zip_names:

            data_path = get_egms_data_path(
                zip_name=zip_name,
                egms_data_dir=egms_data_dir,
            )

            product_samples: list[pd.DataFrame] = []

            # ----------------------------------------------------
            # Read EGMS product in chunks
            # ----------------------------------------------------

            for egms_chunk in iter_egms_points(
                data_path=data_path,
                required_columns=EGMS_REQUIRED_COLUMNS,
            ):

                # ------------------------------------------------
                # Cheap geographic pre-filter
                # ------------------------------------------------

                candidate_points = egms_chunk[
                    egms_chunk["latitude"].between(
                        min_latitude,
                        max_latitude,
                    )
                    & egms_chunk["longitude"].between(
                        min_longitude,
                        max_longitude,
                    )
                ].copy()

                if candidate_points.empty:
                    continue

                # ------------------------------------------------
                # Calculate exact distance
                # ------------------------------------------------

                candidate_points = add_distance_from_uglc(
                    egms_data=candidate_points,
                    longitude=longitude,
                    latitude=latitude,
                )

                # ------------------------------------------------
                # Keep only points inside actual UGLC radius
                # ------------------------------------------------

                candidate_points = candidate_points[
                    candidate_points["distance_from_uglc"]
                    <= radius_meters
                ].copy()

                if candidate_points.empty:
                    continue

                # ------------------------------------------------
                # Add UGLC association information
                # ------------------------------------------------

                candidate_points["uglc_id"] = uglc_id

                candidate_points["uglc_reliability"] = (
                    reliability
                )

                candidate_points["uglc_radius_meters"] = (
                    radius_meters
                )

                candidate_points["uglc_longitude"] = (
                    longitude
                )

                candidate_points["uglc_latitude"] = (
                    latitude
                )

                candidate_points["source_egms_product"] = (
                    zip_name
                )

                product_samples.append(
                    candidate_points
                )

            # ----------------------------------------------------
            # Combine samples from this EGMS product
            # ----------------------------------------------------

            if product_samples:
                product_result = pd.concat(
                    product_samples,
                    ignore_index=True,
                )

                uglc_samples.append(
                    product_result
                )

        # --------------------------------------------------------
        # Combine samples for this UGLC event
        # --------------------------------------------------------

        if uglc_samples:
            uglc_result = pd.concat(
                uglc_samples,
                ignore_index=True,
            )

            all_samples.append(
                uglc_result
            )

    # ------------------------------------------------------------
    # Combine all UGLC events
    # ------------------------------------------------------------

    if not all_samples:
        raise ValueError(
            "No EGMS points were found for any UGLC record."
        )

    result = pd.concat(
        all_samples,
        ignore_index=True,
    )

    print()
    print("Finished sampling all UGLC records.")
    print(
        f"UGLC records processed: "
        f"{total_uglc:,}"
    )
    print(
        f"EGMS positive samples: "
        f"{len(result):,}"
    )
    print(
        f"Unique UGLC events represented: "
        f"{result['uglc_id'].nunique():,}"
    )
    print(
        f"Unique EGMS measurement points: "
        f"{result['pid'].nunique():,}"
    )

    return result


# %%
def create_uglc_search_region(
    longitude: float,
    latitude: float,
    radius_meters: float,
) -> tuple[Polygon, CRS]:
    """
    Create a circular search region around a UGLC point.

    The circle is constructed in a local UTM coordinate system so
    that the radius is expressed in metres.

    Returns
    -------
    tuple[Polygon, CRS]
        The circular polygon and the projected CRS used to create it.
    """

    # Determine the appropriate UTM zone for the point.
    normalized_lon = (longitude + 180) % 360 - 180
    utm_zone = int((normalized_lon + 180) // 6) + 1

    if latitude >= 0:
        epsg_code = 32600 + utm_zone
    else:
        epsg_code = 32700 + utm_zone

    utm_crs = CRS.from_epsg(epsg_code)

    transformer_to_utm = Transformer.from_crs(
        "EPSG:4326",
        utm_crs,
        always_xy=True,
    )

    x, y = transformer_to_utm.transform(
        longitude,
        latitude,
    )

    point = Point(x, y)

    search_region = point.buffer(
        radius_meters,
        quad_segs=16,
    )

    return search_region, utm_crs


# %%
def get_egms_points_in_uglc_bounding_box(
    uglc_record: pd.Series,
    egms_data_paths: list[Path],
) -> tuple[pd.DataFrame, Polygon, CRS]:

    longitude = float(uglc_record["longitude"])
    latitude = float(uglc_record["latitude"])
    reliability = int(uglc_record["RELIABILITY"])

    radius_meters = get_reliability_radius_meters(
        reliability
    )

    if radius_meters is None:
        raise ValueError(
            f"Unsupported reliability class: {reliability}"
        )

    region, region_crs = create_uglc_search_region(
        longitude=longitude,
        latitude=latitude,
        radius_meters=radius_meters,
    )

    min_x, min_y, max_x, max_y = region.bounds

    transformer = Transformer.from_crs(
        region_crs,
        "EPSG:4326",
        always_xy=True,
    )

    min_lon, min_lat = transformer.transform(
        min_x,
        min_y,
    )

    max_lon, max_lat = transformer.transform(
        max_x,
        max_y,
    )

    all_egms_data = []

    for data_path in egms_data_paths:

        try:
            egms_data = read_egms_points(data_path)

            required_columns = {
                "latitude",
                "longitude",
            }

            if not required_columns.issubset(
                egms_data.columns
            ):
                continue

            egms_data = egms_data[
                (egms_data["longitude"] >= min_lon)
                & (egms_data["longitude"] <= max_lon)
                & (egms_data["latitude"] >= min_lat)
                & (egms_data["latitude"] <= max_lat)
            ].copy()

            if len(egms_data) == 0:
                continue

            egms_data["source_file"] = data_path.name

            all_egms_data.append(egms_data)

        except Exception as error:

            print(
                f"Could not read {data_path.name}: "
                f"{error}"
            )

    if not all_egms_data:
        return (
            pd.DataFrame(),
            region,
            region_crs,
        )

    egms_data = pd.concat(
        all_egms_data,
        ignore_index=True,
    )

    if "pid" in egms_data.columns:
        egms_data = egms_data.drop_duplicates(
            subset="pid"
        )

    egms_data = add_distance_from_uglc(
        egms_data=egms_data,
        longitude=longitude,
        latitude=latitude,
    )

    return (
        egms_data,
        region,
        region_crs,
    )


# %%
RELIABILITY_TO_RADIUS_METERS: dict[int, float] = {
    1: 100.0,
    2: 100.0,
    3: 250.0,
    4: 250.0,
    5: 500.0,
    6: 500.0,
    7: 1000.0,
    8: 1000.0,
}


# %%
def get_reliability_radius_meters(
    reliability: int,
) -> Optional[float]:
    """
    Return the spatial uncertainty radius in metres for a UGLC
    reliability class.

    Reliability classes 1-8 have defined upper spatial limits.
    Classes 9 and 10 return None because they do not provide a
    suitable finite radius for this workflow.
    """

    return RELIABILITY_TO_RADIUS_METERS.get(reliability)


# %%
def plot_egms_spatial_distribution(
    uglc_record: pd.Series,
    egms_data: pd.DataFrame,
    region: Polygon,
    region_crs: CRS,
) -> None:
    """
    Plot EGMS measurement points around a UGLC event.

    Point color represents distance from the UGLC center.
    """

    longitude = float(
        uglc_record["longitude"]
    )

    latitude = float(
        uglc_record["latitude"]
    )

    uglc_id = uglc_record.get(
        "ID",
        "Unknown",
    )

    reliability = int(
        uglc_record["RELIABILITY"]
    )

    radius_meters = get_reliability_radius_meters(
        reliability
    )

    if egms_data.empty:

        print(
            "No EGMS points found inside "
            "the bounding box."
        )

        return

    # ------------------------------------------------------------
    # Transform UGLC point to projected coordinates
    # ------------------------------------------------------------

    transformer = Transformer.from_crs(
        "EPSG:4326",
        region_crs,
        always_xy=True,
    )

    uglc_x, uglc_y = transformer.transform(
        longitude,
        latitude,
    )

    egms_x, egms_y = transformer.transform(
        egms_data["longitude"].to_numpy(),
        egms_data["latitude"].to_numpy(),
    )

    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(10, 10)
    )

    # ------------------------------------------------------------
    # EGMS points
    # ------------------------------------------------------------

    scatter = ax.scatter(
        egms_x,
        egms_y,
        c=egms_data["distance_from_uglc"],
        cmap="viridis",
        s=18,
        alpha=0.8,
    )

    # ------------------------------------------------------------
    # UGLC uncertainty region
    # ------------------------------------------------------------

    region_x, region_y = region.exterior.xy

    ax.plot(
        region_x,
        region_y,
        linewidth=2,
        label=(
            f"UGLC uncertainty region "
            f"({radius_meters:.0f} m)"
        ),
    )

    # ------------------------------------------------------------
    # UGLC center
    # ------------------------------------------------------------

    ax.scatter(
        uglc_x,
        uglc_y,
        marker="*",
        s=180,
        edgecolor="black",
        linewidth=1,
        label=f"UGLC ID {uglc_id}",
        zorder=5,
    )

    # ------------------------------------------------------------
    # Colorbar
    # ------------------------------------------------------------

    colorbar = plt.colorbar(
        scatter,
        ax=ax,
    )

    colorbar.set_label(
        "Distance from UGLC center (m)"
    )

    # ------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------

    ax.set_xlabel(
        "Easting (m)"
    )

    ax.set_ylabel(
        "Northing (m)"
    )

    ax.set_title(
        f"EGMS spatial distribution around "
        f"UGLC ID {uglc_id}"
    )

    ax.legend()

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    plt.tight_layout()

    plt.show()


# %%
def read_final_uglc_point_data() -> pd.DataFrame:
    df = pd.read_csv(FINAL_UGLC_POINT_FILE_PATH, index_col=0)
    return df


# %%
uglc_point_data = read_final_uglc_point_data()

# %%
uglc_point_data

# %%
uglc_record = uglc_point_data[uglc_point_data["ID"] == 3347]
display(uglc_record)

# %%
uglc_record = uglc_point_data.loc[3]

# %%
uglc_record

# %%
uglc_egms_mapping = pd.read_csv(
    EGMS_DATA_DIR
    / "uglc_egms_product_mapping.csv",
    index_col="uglc_id"
)

mapped_zip_names = uglc_egms_mapping.loc[
    uglc_record["ID"],
    "egms_zip_name",
].unique()

egms_data_paths = [
    get_egms_data_path(
        zip_name=zip_name,
        egms_data_dir=EGMS_UGLC_DATA_DIR,
    )
    for zip_name in mapped_zip_names
]

print(
    f"Relevant EGMS data files: "
    f"{len(egms_data_paths)}"
)

for path in egms_data_paths:
    print(path)

# %%
egms_data, region, region_crs = (
    get_egms_points_in_uglc_bounding_box(
        uglc_record=uglc_record,
        egms_data_paths=egms_data_paths,
    )
)

# %%
print(
    f"EGMS points in bounding box: "
    f"{len(egms_data)}"
)

print(
    f"Points inside UGLC region: "
    f"{(egms_data['distance_from_uglc'] <= get_reliability_radius_meters(int(uglc_record['RELIABILITY']))).sum()}"
)

# %%
plot_egms_spatial_distribution(
    uglc_record=uglc_record,
    egms_data=egms_data,
    region=region,
    region_crs=region_crs,
)

# %%
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# %%
PCA_FEATURE_COLUMNS = [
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

# %%
EGMS_REQUIRED_COLUMNS = [
    "pid",
    "latitude",
    "longitude",
    *PCA_FEATURE_COLUMNS,
]

# %%
METERS_PER_DEGREE_LATITUDE = 111_320.0

# %%
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def apply_egms_pca(
    egms_data: pd.DataFrame,
    feature_columns: list[str],
    n_components: int = 2,
) -> tuple[pd.DataFrame, PCA, StandardScaler]:

    missing_columns = [
        column
        for column in feature_columns
        if column not in egms_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing PCA columns: {missing_columns}"
        )

    pca_data = egms_data.copy()

    pca_features = pca_data[
        feature_columns
    ].copy()

    pca_features = pca_features.apply(
        pd.to_numeric,
        errors="coerce",
    )

    valid_rows = pca_features.notna().all(axis=1)

    pca_features = pca_features.loc[
        valid_rows
    ]

    pca_data = pca_data.loc[
        valid_rows
    ].copy()

    if len(pca_data) < n_components:
        raise ValueError(
            "Not enough valid EGMS points for PCA."
        )

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(
        pca_features
    )

    pca = PCA(
        n_components=n_components
    )

    principal_components = pca.fit_transform(
        scaled_data
    )

    for component_index in range(n_components):
        pca_data[
            f"PC{component_index + 1}"
        ] = principal_components[:, component_index]

    return pca_data, pca, scaler


# %%
radius_meters = get_reliability_radius_meters(
    int(uglc_record["RELIABILITY"])
)

# %%
pca_egms_data, pca, scaler = apply_egms_pca(
    egms_data=egms_data,
    feature_columns=PCA_FEATURE_COLUMNS,
    # max_distance_from_uglc=radius_meters
)

# %%
print(
    f"EGMS points used in PCA: "
    f"{len(pca_egms_data)}"
)

print(
    "Explained variance ratio:",
    pca.explained_variance_ratio_,
)

print(
    "Total explained variance:",
    pca.explained_variance_ratio_.sum(),
)


# %%
def plot_egms_pca(
    pca_egms_data: pd.DataFrame,
    pca: PCA,
    uglc_record: pd.Series,
) -> None:

    if pca_egms_data.empty:
        print("No valid EGMS points available for PCA.")
        return

    uglc_id = uglc_record["ID"]

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    scatter = ax.scatter(
        pca_egms_data["PC1"],
        pca_egms_data["PC2"],
        c=pca_egms_data["distance_from_uglc"],
        cmap="viridis",
        s=25,
        alpha=0.8,
    )

    colorbar = plt.colorbar(
        scatter,
        ax=ax,
    )

    colorbar.set_label(
        "Distance from UGLC center (m)"
    )

    ax.set_xlabel(
        f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)"
    )

    ax.set_ylabel(
        f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)"
    )

    ax.set_title(
        f"EGMS PCA around UGLC ID {uglc_id}"
    )

    ax.grid(
        alpha=0.2
    )

    plt.tight_layout()
    plt.show()


# %%
plot_egms_pca(
    pca_egms_data=pca_egms_data,
    pca=pca,
    uglc_record=uglc_record,
)

# %%
all_positive_egms = sample_egms_points_for_all_uglc(
    uglc_point_data=uglc_point_data,
    uglc_egms_mapping=uglc_egms_mapping,
    egms_data_dir=EGMS_UGLC_DATA_DIR,
)

# %%
print(all_positive_egms.shape)

print(
    all_positive_egms[
        [
            "uglc_id",
            "pid",
            "distance_from_uglc",
            "uglc_radius_meters",
        ]
    ].head()
)

# %%
print(
    all_positive_egms["uglc_radius_meters"]
    .value_counts()
    .sort_index()
)

# %%
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed_data" / "EGMS_UGLC"

# %%
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# %%
POSITIVE_EGMS_OUTPUT_PATH = (
    PROCESSED_DATA_DIR
    / "all_positive_egms.csv"
)

# %%
all_positive_egms.to_csv(
    POSITIVE_EGMS_OUTPUT_PATH,
    index=False,
)

# %%
import matplotlib.pyplot as plt


def plot_all_positive_egms_pca(
    pca_egms_data: pd.DataFrame,
    pca: PCA,
) -> None:

    if pca_egms_data.empty:
        print("No EGMS points available for PCA plot.")
        return

    fig, ax = plt.subplots(
        figsize=(12, 9)
    )

    scatter = ax.scatter(
        pca_egms_data["PC1"],
        pca_egms_data["PC2"],
        c=pca_egms_data["distance_from_uglc"],
        cmap="viridis",
        s=12,
        alpha=0.65,
    )

    colorbar = plt.colorbar(
        scatter,
        ax=ax,
    )

    colorbar.set_label(
        "Distance from associated UGLC location (m)"
    )

    ax.set_xlabel(
        f"PC1 "
        f"({pca.explained_variance_ratio_[0] * 100:.1f}% variance)"
    )

    ax.set_ylabel(
        f"PC2 "
        f"({pca.explained_variance_ratio_[1] * 100:.1f}% variance)"
    )

    ax.set_title(
        "PCA of EGMS measurements associated "
        "with UGLC landslides"
    )

    ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()


# %%
all_positive_pca_egms_data, all_positive_pca, all_positive_scaler = apply_egms_pca(
    egms_data=all_positive_egms,
    feature_columns=PCA_FEATURE_COLUMNS,
    # max_distance_from_uglc=radius_meters
)

# %%
plot_all_positive_egms_pca(
    pca_egms_data=all_positive_pca_egms_data,
    pca=all_positive_pca,
)

# %%
