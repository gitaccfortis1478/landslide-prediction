import pandas as pd
from pathlib import Path
from typing import Literal
import current_data_details


LEVEL: Literal["L2A", "L2B", "L3"] = current_data_details.LEVEL

INPUT_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "grid_aggregation.parquet"
)

OUTPUT_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "grid_aggregation_filtered.parquet"
)

df = pd.read_parquet(INPUT_FILE)

filtered_df = df[df["keep_for_model"] == True].drop(columns="keep_for_model")

filtered_df.rename(columns={
    "spatial_verdict": "verdict"
}, inplace=True)

print("Total Rows")
print(len(df))

print("Valid Rows")
print(len(filtered_df))

print(f"Saved result to: {OUTPUT_FILE}")

filtered_df.to_parquet(
    OUTPUT_FILE,
    index=False,
    compression="snappy"
)