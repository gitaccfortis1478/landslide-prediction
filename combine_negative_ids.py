from pathlib import Path
import pandas as pd
from typing import Literal
import current_data_details


LEVEL: Literal["L2A", "L2B", "L3"] = current_data_details.LEVEL

INPUT_DIR = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "processed_data"
    / LEVEL
    / "background_new"
    / "individual_products"
)

OUTPUT_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "negative_ids.csv"
)


def main() -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(INPUT_DIR.glob("*.csv"))

    print(f"Found {len(csv_files):,} CSV files.")

    if not csv_files:
        print("No CSV files found.")
        return

    if OUTPUT_FILE.exists():
        OUTPUT_FILE.unlink()

    total_rows = 0
    
    first_chunk = True
    
    for file_number, csv_file in enumerate(csv_files, start=1):
        print(
            f"[{file_number}/{len(csv_files)}] "
            f"Processing {csv_file.name}"
        )

        for chunk in pd.read_csv(
            csv_file,
            chunksize=100_000,
        ):
            chunk.to_csv(
                OUTPUT_FILE,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
            )

            first_chunk = False
            
            total_rows += len(chunk)
            
    print()
    print("=" * 60)
    print("COMBINATION COMPLETE")
    print("=" * 60)
    print(f"Files: {len(csv_files):,}")
    print(f"Rows:  {total_rows:,}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()