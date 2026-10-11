from pathlib import Path
from pyproj import Transformer
import pandas as pd
import rasterio
from typing import Literal
import current_data_details

# ============================================================
# Configuration
# ============================================================

LEVEL: Literal["L2A", "L2B", "L3"] = current_data_details.LEVEL

ELSUS_DATA_DIR = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "downloaded_data"
    / "ELSUS"
)

ELSUS_SUSCEPTIBILITY_PATH = (
    ELSUS_DATA_DIR
    / "elsus_v2.tif_"
    / "elsus_v2.tif"
)

UGLC_POINT_FILE_PATH = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "delimiter_fixed_data"
    / "UGLC"
    / "Final_UGLC_point.csv"
)

OUTPUT_DIR = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "processed_data"
    / LEVEL
    / "ELSUS"
)

OUTPUT_FILE_PATH = (
    OUTPUT_DIR
    / "UGLC_with_ELSUS_susceptibility.csv"
)


# ELSUS v2 susceptibility coding
ELSUS_SUSCEPTIBILITY_CLASSES = {
    0: "No data",
    1: "Very low",
    2: "Low",
    3: "Moderate",
    4: "High",
    5: "Very high",
}


# ============================================================
# UGLC loading
# ============================================================

def load_uglc_point_data(
    file_path: Path,
) -> pd.DataFrame:
    """Load the final UGLC point dataset."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"UGLC file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = [
        "ID",
        "longitude",
        "latitude",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "UGLC dataset is missing required columns: "
            f"{missing_columns}"
        )

    return df


# ============================================================
# ELSUS information
# ============================================================

def print_elsus_raster_information(
    raster: rasterio.io.DatasetReader,
) -> None:
    """Print basic information about the ELSUS raster."""

    print()
    print("=" * 60)
    print("ELSUS RASTER INFORMATION")
    print("=" * 60)

    print(f"CRS:       {raster.crs}")
    print(f"Width:     {raster.width:,} pixels")
    print(f"Height:    {raster.height:,} pixels")
    print(f"Band count: {raster.count}")
    print(f"Resolution: {raster.res}")
    print(f"NoData:    {raster.nodata}")
    print(f"Bounds:    {raster.bounds}")

    print("=" * 60)


# ============================================================
# ELSUS extraction
# ============================================================

def extract_elsus_susceptibility(
    uglc_data: pd.DataFrame,
    raster: rasterio.io.DatasetReader,
) -> pd.DataFrame:
    """
    Extract the ELSUS susceptibility class at every UGLC point.

    UGLC coordinates are stored as longitude/latitude in EPSG:4326.
    They are transformed into the CRS of the ELSUS raster before
    sampling.
    """

    # --------------------------------------------------------
    # Transform UGLC coordinates to the ELSUS raster CRS
    # --------------------------------------------------------

    transformer = Transformer.from_crs(
        "EPSG:4326",
        raster.crs,
        always_xy=True,
    )

    elsus_x, elsus_y = transformer.transform(
        uglc_data["longitude"].to_numpy(),
        uglc_data["latitude"].to_numpy(),
    )
    
    print()
    print("Transformed UGLC coordinate range:")
    print(
        f"X: {elsus_x.min():,.2f} "
        f"to {elsus_x.max():,.2f}"
    )
    print(
        f"Y: {elsus_y.min():,.2f} "
        f"to {elsus_y.max():,.2f}"
    )

    print()
    print("ELSUS raster bounds:")
    print(
        f"X: {raster.bounds.left:,.2f} "
        f"to {raster.bounds.right:,.2f}"
    )
    print(
        f"Y: {raster.bounds.bottom:,.2f} "
        f"to {raster.bounds.top:,.2f}"
    )

    coordinates = list(
        zip(
            elsus_x,
            elsus_y,
        )
    )

    # --------------------------------------------------------
    # Sample the ELSUS raster
    # --------------------------------------------------------

    samples = list(
        raster.sample(coordinates)
    )

    susceptibility_values = [
        sample[0]
        for sample in samples
    ]

    result = uglc_data.copy()

    result["elsus_susceptibility_raw"] = (
        susceptibility_values
    )

    result["elsus_susceptibility"] = (
        result["elsus_susceptibility_raw"]
        .replace(0, pd.NA)
    )

    result["elsus_susceptibility_label"] = (
        result["elsus_susceptibility_raw"]
        .map(ELSUS_SUSCEPTIBILITY_CLASSES)
    )

    return result

# ============================================================
# Assessment
# ============================================================

def print_susceptibility_summary(
    uglc_data: pd.DataFrame,
) -> None:
    """Print the distribution of ELSUS susceptibility classes."""

    counts = (
        uglc_data[
            "elsus_susceptibility"
        ]
        .value_counts(dropna=False)
        .sort_index()
    )

    print()
    print("=" * 60)
    print("ELSUS SUSCEPTIBILITY AT UGLC LOCATIONS")
    print("=" * 60)

    for value, count in counts.items():

        if pd.isna(value):
            label = "Missing"
        else:
            label = ELSUS_SUSCEPTIBILITY_CLASSES.get(
                int(value),
                "Unknown",
            )

        print(
            f"{int(value) if not pd.isna(value) else 'NA'} "
            f"({label}): {count:,}"
        )

    print("=" * 60)


# ============================================================
# Main
# ============================================================

def main() -> None:

    print("Loading UGLC point data...")

    uglc_data = load_uglc_point_data(
        UGLC_POINT_FILE_PATH
    )

    print(
        f"Loaded {len(uglc_data):,} UGLC records."
    )

    if not ELSUS_SUSCEPTIBILITY_PATH.exists():
        raise FileNotFoundError(
            "ELSUS susceptibility raster not found: "
            f"{ELSUS_SUSCEPTIBILITY_PATH}"
        )

    print()
    print(
        "Opening ELSUS susceptibility raster..."
    )

    with rasterio.open(
        ELSUS_SUSCEPTIBILITY_PATH
    ) as raster:

        print_elsus_raster_information(
            raster
        )

        uglc_data = extract_elsus_susceptibility(
            uglc_data=uglc_data,
            raster=raster,
        )
        
        print(
            uglc_data["elsus_susceptibility"]
            .value_counts(dropna=False)
            .sort_index()
        )

        print()

        print(
            uglc_data["elsus_susceptibility"].isna().sum()
        )

    print_susceptibility_summary(
        uglc_data
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    uglc_data.to_csv(
        OUTPUT_FILE_PATH,
        index=False,
    )

    print()
    print(
        f"Saved assessment to:\n"
        f"{OUTPUT_FILE_PATH}"
    )
    
    nodata_by_country = (
        uglc_data[
            uglc_data["elsus_susceptibility"].isna()
        ]
        .groupby("COUNTRY")
        .size()
        .sort_values(ascending=False)
    )

    print()
    print("UGLC records with ELSUS NoData by country:")
    print(nodata_by_country)
    
    valid_by_country = (
        uglc_data.groupby("COUNTRY")
        .agg(
            total_uglc=("ID", "size"),
            elsus_valid=("elsus_susceptibility", "count"),
        )
    )

    valid_by_country["elsus_coverage_percent"] = (
        100
        * valid_by_country["elsus_valid"]
        / valid_by_country["total_uglc"]
    )
    
    print("UGLC ELSUS Valid Susceptibility")

    print(valid_by_country.sort_values(
        "elsus_coverage_percent"
    ))


if __name__ == "__main__":
    main()