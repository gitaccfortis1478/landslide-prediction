from pathlib import Path
from typing import Literal
import pandas as pd
import current_data_details


# ============================================================
# Configuration
# ============================================================

LEVEL: Literal["L2A", "L2B", "L3"] = current_data_details.LEVEL

GRID_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "grid_aggregation_filtered.parquet"
)

NEGATIVE_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "sampled_negative_grids.parquet"
)

OUTPUT_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "grid_aggregation_final_filtered.parquet"
)


# ============================================================
# Main
# ============================================================

def main() -> None:
    print("=" * 70)
    print("COMBINING FINAL GRID DATASET")
    print("=" * 70)

    # --------------------------------------------------------
    # Load source grid dataset
    # --------------------------------------------------------

    print()
    print("Loading grid dataset...")

    grid_df = pd.read_parquet(GRID_FILE)

    positive_df = grid_df[
        grid_df["verdict"] == "landslide"
    ].copy()

    print(f"  Positive grids: {len(positive_df):,}")

    # --------------------------------------------------------
    # Load sampled negative grids
    # --------------------------------------------------------

    print()
    print("Loading sampled negative grids...")

    negative_df = pd.read_parquet(NEGATIVE_FILE)

    print(f"  Negative grids: {len(negative_df):,}")

    # --------------------------------------------------------
    # Remove sampling-only columns
    # --------------------------------------------------------

    sampling_columns = [
        "purity_stratum",
        "susceptibility_stratum",
        "sampling_stratum",
    ]

    negative_df = negative_df.drop(
        columns=sampling_columns,
        errors="ignore",
    )

    # --------------------------------------------------------
    # Make sure both datasets have the same columns
    # --------------------------------------------------------

    positive_columns = set(positive_df.columns)
    negative_columns = set(negative_df.columns)

    if positive_columns != negative_columns:
        only_positive = sorted(
            positive_columns - negative_columns
        )
        only_negative = sorted(
            negative_columns - positive_columns
        )

        if only_positive:
            print()
            print("Columns only present in positive dataset:")
            for column in only_positive:
                print(f"  {column}")

        if only_negative:
            print()
            print("Columns only present in negative dataset:")
            for column in only_negative:
                print(f"  {column}")

        raise ValueError(
            "Positive and negative datasets do not have "
            "the same columns."
        )

    # Preserve the positive dataset's column order.
    negative_df = negative_df[
        positive_df.columns
    ]

    # --------------------------------------------------------
    # Combine
    # --------------------------------------------------------

    print()
    print("Combining datasets...")

    final_df = pd.concat(
        [positive_df, negative_df],
        ignore_index=True,
    )

    # Shuffle rows so positives and negatives are not grouped.
    final_df = final_df.sample(
        frac=1.0,
        random_state=42,
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    print()
    print("Final dataset:")
    print(f"  Total grids:      {len(final_df):,}")
    print(
        f"  Landslide grids:  "
        f"{(final_df['verdict'] == 'landslide').sum():,}"
    )
    print(
        f"  Non-landslide:    "
        f"{(final_df['verdict'] == 'non_landslide').sum():,}"
    )

    print(
        f"  Columns:          {len(final_df.columns):,}"
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_df.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    print()
    print("Saved:")
    print(f"  {OUTPUT_FILE}")


if __name__ == "__main__":
    main()