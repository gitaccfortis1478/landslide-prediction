from pathlib import Path
import shutil
import pandas as pd
import rasterio
from pyproj import Transformer
from typing import Literal
import current_data_details


# ============================================================
# Configuration
# ============================================================


LEVEL: Literal["L2A", "L2B", "L3"] = current_data_details.LEVEL

INPUT_FILE_PATH = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "processed_data"
    / LEVEL
    / "EGMS_UGLC"
    / "all_positive_egms.csv"
)

ELSUS_RASTER_PATH = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "downloaded_data"
    / "ELSUS"
    / "elsus_v2.tif_"
    / "elsus_v2.tif"
)

OUTPUT_FILE_PATH = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "processed_data"
    / LEVEL
    / "EGMS_UGLC"
    / "all_positive_egms_with_elsus.csv"
)

POSITIVE_IDS_FILE_PATH = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "positive_ids.csv"
)

READ_CHUNK_SIZE = 50_000


# ============================================================
# ELSUS configuration
# ============================================================

ELSUS_SUSCEPTIBILITY_CLASSES = {
    0: "No data",
    1: "Very low",
    2: "Low",
    3: "Moderate",
    4: "High",
    5: "Very high",
}


OUTPUT_COLUMNS = [
    "pid",
    "latitude",
    "longitude",
    "elsus_class",
    "elsus_susceptibility",
    "source_egms_product",
]


# ============================================================
# Main processing
# ============================================================

def main() -> None:
    print("=" * 70)
    print("ADDING ELSUS VALUES TO POSITIVE EGMS POINTS")
    print("=" * 70)

    print(f"Input:  {INPUT_FILE_PATH}")
    print(f"ELSUS:  {ELSUS_RASTER_PATH}")
    print(f"Output: {OUTPUT_FILE_PATH}")
    print()

    OUTPUT_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE_PATH.exists():
        print(f"Removing existing output file: {OUTPUT_FILE_PATH}")
        OUTPUT_FILE_PATH.unlink()

    print("Opening ELSUS raster...")

    with rasterio.open(ELSUS_RASTER_PATH) as raster:

        print(f"  CRS:        {raster.crs}")
        print(f"  Resolution: {raster.res}")
        print(f"  Width:      {raster.width:,}")
        print(f"  Height:     {raster.height:,}")
        print(f"  NoData:     {raster.nodata}")
        print()

        transformer = Transformer.from_crs(
            "EPSG:4326",
            raster.crs,
            always_xy=True,
        )

        print("Processing positive EGMS points in chunks...")
        print()

        first_chunk = True
        total_rows = 0

        for chunk_number, chunk in enumerate(
            pd.read_csv(
                INPUT_FILE_PATH,
                usecols=[
                    "pid",
                    "latitude",
                    "longitude",
                    "source_egms_product",
                ],
                chunksize=READ_CHUNK_SIZE,
            ),
            start=1,
        ):
            print(
                f"Chunk {chunk_number}: "
                f"{len(chunk):,} points"
            )

            # ------------------------------------------------
            # Convert coordinates from WGS84 to ELSUS CRS
            # ------------------------------------------------

            elsus_x, elsus_y = transformer.transform(
                chunk["longitude"].to_numpy(),
                chunk["latitude"].to_numpy(),
            )

            # ------------------------------------------------
            # Sample ELSUS raster
            # ------------------------------------------------

            coordinates = list(zip(elsus_x, elsus_y))

            samples = list(
                raster.sample(coordinates)
            )

            elsus_values = [
                int(sample[0])
                for sample in samples
            ]

            # ------------------------------------------------
            # Add ELSUS information
            # ------------------------------------------------

            chunk["elsus_class"] = elsus_values

            chunk["elsus_susceptibility"] = [
                ELSUS_SUSCEPTIBILITY_CLASSES.get(
                    value,
                    "Unknown",
                )
                for value in elsus_values
            ]

            # ------------------------------------------------
            # Keep only required columns
            # ------------------------------------------------

            output_chunk = chunk[OUTPUT_COLUMNS]

            # ------------------------------------------------
            # Append to output CSV
            # ------------------------------------------------

            output_chunk.to_csv(
                OUTPUT_FILE_PATH,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
            )

            first_chunk = False
            total_rows += len(output_chunk)

            print(
                f"  Total processed: {total_rows:,}"
            )
            
    shutil.copy(OUTPUT_FILE_PATH, POSITIVE_IDS_FILE_PATH)

    print()
    print("=" * 70)
    print("PROCESSING COMPLETE")
    print("=" * 70)
    print(f"Rows written: {total_rows:,}")
    print(f"Output: {OUTPUT_FILE_PATH}")
    print()


if __name__ == "__main__":
    main()