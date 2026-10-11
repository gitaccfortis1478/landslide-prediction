from pathlib import Path
from typing import Literal

import numpy as np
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

OUTPUT_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "sampled_negative_grids.parquet"
)

RANDOM_SEED = 42

# Desired negative : positive ratio
NEGATIVE_TO_POSITIVE_RATIO = 10


# ============================================================
# Purity strata
# ============================================================

def assign_purity_stratum(
    non_landslide_fraction: float,
) -> str | None:
    """
    Assign a non-landslide grid to one of five purity strata.

    1 = exactly 100% non-landslide
    2 = >95% and <100%
    3 = >90% and <=95%
    4 = >85% and <=90%
    5 = >80% and <=85%

    Values <=80% are excluded.
    """
    if pd.isna(non_landslide_fraction):
        return None

    if non_landslide_fraction == 1.0:
        return "1"

    if non_landslide_fraction > 0.95:
        return "2"

    if non_landslide_fraction > 0.90:
        return "3"

    if non_landslide_fraction > 0.85:
        return "4"

    if non_landslide_fraction > 0.80:
        return "5"

    return None


# ============================================================
# Susceptibility strata
# ============================================================

def assign_susceptibility_stratum(
    row: pd.Series,
) -> str | None:
    """
    Determine the dominant susceptibility class among:

        VL = Very Low
        L  = Low
        M  = Moderate

    based on the number of EGMS points in each class.

    Tie-breaking follows the column order:
        Very Low > Low > Moderate
    """
    susceptibility_counts = {
        "A": row["vl_count"],
        "B": row["l_count"],
        "C": row["m_count"],
    }

    valid_counts = {
        key: value
        for key, value in susceptibility_counts.items()
        if pd.notna(value)
    }

    if not valid_counts:
        return None

    maximum_count = max(valid_counts.values())

    # Deterministic tie-breaking:
    # A (Very Low) > B (Low) > C (Moderate)
    for stratum in ("A", "B", "C"):
        if stratum in valid_counts and valid_counts[stratum] == maximum_count:
            return stratum

    return None


# ============================================================
# Calculate how many samples to take from each stratum
# ============================================================

def calculate_stratum_sample_sizes(
    stratum_sizes: dict[str, int],
    target_sample_count: int,
) -> dict[str, int]:
    """
    Allocate samples as evenly as possible across all non-empty
    strata.

    Small strata are allowed to exhaust. Their unused quota is
    automatically redistributed among the remaining strata.
    """
    sample_sizes = {
        stratum: 0
        for stratum, size in stratum_sizes.items()
        if size > 0
    }

    remaining = min(
        target_sample_count,
        sum(stratum_sizes.values()),
    )

    active_strata = [
        stratum
        for stratum, size in stratum_sizes.items()
        if size > 0
    ]

    while remaining > 0 and active_strata:
        active_count = len(active_strata)

        base_quota, remainder = divmod(
            remaining,
            active_count,
        )

        # Give the extra samples to the first strata.
        # The dataframe itself is randomly shuffled later, so
        # this only affects the final quota allocation.
        quotas = {}

        for index, stratum in enumerate(active_strata):
            quota = base_quota

            if index < remainder:
                quota += 1

            available = stratum_sizes[stratum] - sample_sizes[stratum]

            quotas[stratum] = min(quota, available)

        allocated_this_round = sum(quotas.values())

        if allocated_this_round == 0:
            break

        for stratum, quota in quotas.items():
            sample_sizes[stratum] += quota

        remaining -= allocated_this_round

        # Remove exhausted strata.
        active_strata = [
            stratum
            for stratum in active_strata
            if sample_sizes[stratum] < stratum_sizes[stratum]
        ]

    return sample_sizes


# ============================================================
# Main
# ============================================================

def main() -> None:
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("STRATIFIED NEGATIVE GRID SAMPLING")
    print("=" * 70)

    print()
    print(f"Input:")
    print(f"  {GRID_FILE}")

    print()
    print(f"Output:")
    print(f"  {OUTPUT_FILE}")

    # --------------------------------------------------------
    # Load grid dataset
    # --------------------------------------------------------

    print()
    print("Loading grid dataset...")

    df = pd.read_parquet(GRID_FILE)

    print(f"  Total grids: {len(df):,}")

    # --------------------------------------------------------
    # Count positive grids
    # --------------------------------------------------------

    positive_mask = df["verdict"].eq("landslide")
    negative_mask = df["verdict"].eq("non_landslide")

    positive_count = int(positive_mask.sum())
    negative_count = int(negative_mask.sum())

    print()
    print("Existing classes:")
    print(f"  Landslide grids:     {positive_count:,}")
    print(f"  Non-landslide grids: {negative_count:,}")

    target_negative_count = (
        positive_count * NEGATIVE_TO_POSITIVE_RATIO
    )

    print()
    print(
        f"Target negative count "
        f"({NEGATIVE_TO_POSITIVE_RATIO}:1): "
        f"{target_negative_count:,}"
    )

    # --------------------------------------------------------
    # Select candidate negatives
    # --------------------------------------------------------

    print()
    print("Preparing candidate negative grids...")

    negatives = df.loc[negative_mask].copy()

    # --------------------------------------------------------
    # Assign purity strata
    # --------------------------------------------------------

    negatives["purity_stratum"] = negatives[
        "non_landslide_point_fraction"
    ].apply(assign_purity_stratum)

    # Remove grids that do not satisfy the >80% requirement.
    negatives = negatives[
        negatives["purity_stratum"].notna()
    ].copy()

    # --------------------------------------------------------
    # Assign susceptibility strata
    # --------------------------------------------------------

    negatives["susceptibility_stratum"] = negatives.apply(
        assign_susceptibility_stratum,
        axis=1,
    )

    # Remove grids where no majority class can be determined.
    negatives = negatives[
        negatives["susceptibility_stratum"].notna()
    ].copy()

    # --------------------------------------------------------
    # Combined 15 strata
    # --------------------------------------------------------

    negatives["sampling_stratum"] = (
        negatives["purity_stratum"]
        + negatives["susceptibility_stratum"]
    )

    stratum_sizes = (
        negatives["sampling_stratum"]
        .value_counts()
        .sort_index()
        .astype(int)
        .to_dict()
    )

    print()
    print("Candidate negative grids after filtering:")
    print(f"  {len(negatives):,}")

    print()
    print("Stratum sizes:")

    for stratum in (
        "1A", "1B", "1C",
        "2A", "2B", "2C",
        "3A", "3B", "3C",
        "4A", "4B", "4C",
        "5A", "5B", "5C",
    ):
        print(
            f"  {stratum}: "
            f"{stratum_sizes.get(stratum, 0):,}"
        )

    # --------------------------------------------------------
    # Check whether enough candidates exist
    # --------------------------------------------------------

    total_candidates = sum(stratum_sizes.values())

    if total_candidates < target_negative_count:
        print()
        print(
            "WARNING: There are not enough candidate negative "
            "grids to reach the requested 10:1 ratio."
        )
        print(
            f"  Requested: {target_negative_count:,}"
        )
        print(
            f"  Available: {total_candidates:,}"
        )

    # --------------------------------------------------------
    # Determine sample size for each stratum
    # --------------------------------------------------------

    sample_sizes = calculate_stratum_sample_sizes(
        stratum_sizes=stratum_sizes,
        target_sample_count=target_negative_count,
    )

    actual_target_count = sum(sample_sizes.values())

    print()
    print("Allocated sample sizes:")

    for stratum in (
        "1A", "1B", "1C",
        "2A", "2B", "2C",
        "3A", "3B", "3C",
        "4A", "4B", "4C",
        "5A", "5B", "5C",
    ):
        available = stratum_sizes.get(stratum, 0)
        selected = sample_sizes.get(stratum, 0)

        print(
            f"  {stratum}: "
            f"{selected:,} / {available:,}"
        )

    print()
    print(
        f"Total grids to sample: {actual_target_count:,}"
    )

    # --------------------------------------------------------
    # Perform random sampling within each stratum
    # --------------------------------------------------------

    rng = np.random.default_rng(RANDOM_SEED)

    sampled_parts: list[pd.DataFrame] = []

    for stratum in (
        "1A", "1B", "1C",
        "2A", "2B", "2C",
        "3A", "3B", "3C",
        "4A", "4B", "4C",
        "5A", "5B", "5C",
    ):
        sample_size = sample_sizes.get(stratum, 0)

        if sample_size == 0:
            continue

        stratum_df = negatives[
            negatives["sampling_stratum"] == stratum
        ]

        # Randomly choose without replacement.
        sampled_indices = rng.choice(
            stratum_df.index.to_numpy(),
            size=sample_size,
            replace=False,
        )

        sampled_parts.append(
            stratum_df.loc[sampled_indices]
        )

    # --------------------------------------------------------
    # Combine sampled strata
    # --------------------------------------------------------

    sampled_negatives = pd.concat(
        sampled_parts,
        ignore_index=True,
    )

    # Shuffle final dataset so rows are not grouped by stratum.
    sampled_negatives = sampled_negatives.sample(
        frac=1.0,
        random_state=RANDOM_SEED,
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    sampled_negatives.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # Final diagnostics
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("SAMPLING COMPLETE")
    print("=" * 70)

    print()
    print(
        f"Selected negative grids: "
        f"{len(sampled_negatives):,}"
    )

    print(
        f"Positive grids: "
        f"{positive_count:,}"
    )

    print(
        f"Actual negative:positive ratio: "
        f"{len(sampled_negatives) / positive_count:.2f}:1"
    )

    print()
    print("Final stratum distribution:")

    final_stratum_counts = (
        sampled_negatives["sampling_stratum"]
        .value_counts()
        .sort_index()
    )

    for stratum in (
        "1A", "1B", "1C",
        "2A", "2B", "2C",
        "3A", "3B", "3C",
        "4A", "4B", "4C",
        "5A", "5B", "5C",
    ):
        print(
            f"  {stratum}: "
            f"{final_stratum_counts.get(stratum, 0):,}"
        )

    print()
    print(f"Saved to:")
    print(f"  {OUTPUT_FILE}")


if __name__ == "__main__":
    main()