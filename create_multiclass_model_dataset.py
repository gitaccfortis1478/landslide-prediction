from __future__ import annotations

import random
from bisect import bisect_right
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

LEVEL: Literal["L2A", "L2B", "L3"] = "L2B"

ALL_DETAILS_FILE = (
    PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "all_details_of_final_grids.csv"
)

GRID_UGLC_MAPPING_FILE = (
    PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "grid_uglc_mapping.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "model_dataset"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "landslide_multiclass_dataset.csv"
)


# ------------------------------------------------------------
# Sampling
# ------------------------------------------------------------

# Target number. Because closely spaced events can cause
# duplicate/incompatible cutoffs, the actual number can be
# lower for some events.
CUTOFFS_PER_EVENT = 10

NEGATIVE_CUTOFFS_PER_GRID = 5

RANDOM_SEED = 42

# Number of random attempts when searching for a valid cutoff.
CUTOFF_SEARCH_ATTEMPTS = 250

# We use these ranges to generate additional exploratory
# cutoffs around an event. These are not fixed offsets.
LOCAL_CONTEXT_DAYS = 180

# Number of exploratory local/global cutoffs after the
# four target-window cutoffs and two no-event cutoffs.
EXPLORATORY_CUTOFFS = 4

# Two deliberately no-event cutoffs are attempted per event.
NO_EVENT_CUTOFFS = 2

# Four mandatory target-window classes.
TARGET_CLASS_RANGES = {
    "landslide_in_next_1_to_7_days": (1, 7),
    "landslide_in_next_8_to_14_days": (8, 14),
    "landslide_in_next_15_to_21_days": (15, 21),
    "landslide_in_next_22_to_28_days": (22, 28),
}


TARGET_COLUMNS = [
    "landslide_in_next_1_to_7_days",
    "landslide_in_next_8_to_14_days",
    "landslide_in_next_15_to_21_days",
    "landslide_in_next_22_to_28_days",
    "no_landslide_within_next_28_days",
]


# ============================================================
# Model features
# ============================================================

STATIC_FEATURE_COLUMNS = [
    "vl_fraction",
    "l_fraction",
    "m_fraction",
    "h_fraction",
    "vh_fraction",

    "mean_height_ortho",
    "std_height_ortho",
    "mean_height_ellipse",
    "std_height_ellipse",
    "mean_rmse_ts",
    "std_rmse_ts",
    "mean_temporal_coherence",
    "std_temporal_coherence",
    "mean_amplitude_dispersion",
    "std_amplitude_dispersion",
    "mean_incidence_angle",
    "std_incidence_angle",
    "mean_track_angle",
    "std_track_angle",
    "mean_los_east",
    "std_los_east",
    "mean_los_north",
    "std_los_north",
    "mean_los_up",
    "std_los_up",
    "mean_mean_velocity",
    "std_mean_velocity",
    "mean_mean_velocity_std",
    "std_mean_velocity_std",
    "mean_acceleration",
    "std_acceleration",
    "mean_acceleration_std",
    "std_acceleration_std",
    "mean_seasonality",
    "std_seasonality",
    "mean_seasonality_std",
    "std_seasonality_std",
]


# ============================================================
# Date-column handling
# ============================================================

def get_mean_date_columns(
    columns: list[str],
) -> dict[pd.Timestamp, str]:
    """
    Find all mean_YYYYMMDD columns and map their dates
    to column names.
    """
    result: dict[pd.Timestamp, str] = {}

    for column in columns:
        if not column.startswith("mean_"):
            continue

        date_text = column.removeprefix("mean_")

        if len(date_text) != 8 or not date_text.isdigit():
            continue

        try:
            date = pd.to_datetime(
                date_text,
                format="%Y%m%d",
            )

        except ValueError:
            continue

        result[date.normalize()] = column

    return result


def get_std_column(
    date: pd.Timestamp,
    columns: set[str],
) -> str | None:
    """
    Return the std_YYYYMMDD column corresponding to a date,
    if it exists.
    """
    column = f"std_{date.strftime('%Y%m%d')}"

    if column in columns:
        return column

    return None


# ============================================================
# UGLC events
# ============================================================

def load_events_by_grid() -> dict[
    tuple[int, int],
    list[tuple[int, pd.Timestamp]],
]:
    """
    Load the grid -> UGLC event mapping.

    Returns:

        {
            (grid_x, grid_y): [
                (uglc_id, event_start_date),
                ...
            ]
        }

    Events are sorted chronologically.
    """

    mapping = pd.read_csv(
        GRID_UGLC_MAPPING_FILE,
        usecols=[
            "grid_x",
            "grid_y",
            "uglc_id",
            "event_start_date",
        ],
    )

    mapping["grid_x"] = pd.to_numeric(
        mapping["grid_x"],
        errors="coerce",
    )

    mapping["grid_y"] = pd.to_numeric(
        mapping["grid_y"],
        errors="coerce",
    )

    mapping["uglc_id"] = pd.to_numeric(
        mapping["uglc_id"],
        errors="coerce",
    )

    mapping["event_start_date"] = pd.to_datetime(
        mapping["event_start_date"],
        errors="coerce",
    ).dt.normalize()

    mapping = mapping.dropna(
        subset=[
            "grid_x",
            "grid_y",
            "uglc_id",
            "event_start_date",
        ]
    ).copy()

    # Prevent the same event being represented multiple times
    # for the same grid.
    mapping = mapping.drop_duplicates(
        subset=[
            "grid_x",
            "grid_y",
            "uglc_id",
        ]
    )

    events_by_grid: dict[
        tuple[int, int],
        list[tuple[int, pd.Timestamp]],
    ] = {}

    for row in mapping.itertuples(index=False):
        grid_key = (
            int(row.grid_x),
            int(row.grid_y),
        )

        events_by_grid.setdefault(
            grid_key,
            [],
        ).append(
            (
                int(row.uglc_id),
                row.event_start_date,
            )
        )

    for grid_key in events_by_grid:
        events_by_grid[grid_key].sort(
            key=lambda item: item[1]
        )

    return events_by_grid


# ============================================================
# EGMS observation handling
# ============================================================

def get_four_latest_observations(
    cutoff_date: pd.Timestamp,
    available_dates: list[pd.Timestamp],
) -> list[pd.Timestamp] | None:
    """
    Return the four most recent EGMS dates <= cutoff.

    Dates are returned oldest -> newest.
    """

    position = bisect_right(
        available_dates,
        cutoff_date,
    )

    if position < 4:
        return None

    return available_dates[
        position - 4 : position
    ]


def get_n_latest_observations(
    n: int,
    cutoff_date: pd.Timestamp,
    available_dates: list[pd.Timestamp],
) -> list[pd.Timestamp] | None:
    """
    Return the four most recent EGMS dates <= cutoff.

    Dates are returned oldest -> newest.
    """

    position = bisect_right(
        available_dates,
        cutoff_date,
    )

    if position < n:
        return None

    return available_dates[
        position - n : position
    ]


# ============================================================
# Target classification
# ============================================================

def classify_cutoff(
    cutoff_date: pd.Timestamp,
    event_dates: list[pd.Timestamp],
) -> tuple[str, pd.Timestamp | None]:
    """
    Determine the target class from the earliest UGLC event
    strictly after the cutoff date.

    This is the central rule for the multiclass target.
    """

    position = bisect_right(
        event_dates,
        cutoff_date,
    )

    if position >= len(event_dates):
        return (
            "no_landslide_within_next_28_days",
            None,
        )

    next_event_date = event_dates[position]

    days_until_event = (
        next_event_date - cutoff_date
    ).days

    if 1 <= days_until_event <= 7:
        return (
            "landslide_in_next_1_to_7_days",
            next_event_date,
        )

    if 8 <= days_until_event <= 14:
        return (
            "landslide_in_next_8_to_14_days",
            next_event_date,
        )

    if 15 <= days_until_event <= 21:
        return (
            "landslide_in_next_15_to_21_days",
            next_event_date,
        )

    if 22 <= days_until_event <= 28:
        return (
            "landslide_in_next_22_to_28_days",
            next_event_date,
        )

    return (
        "no_landslide_within_next_28_days",
        None,
    )


# ============================================================
# Cutoff validation
# ============================================================

def is_valid_cutoff(
    cutoff_date: pd.Timestamp,
    available_dates: list[pd.Timestamp],
    event_dates: list[pd.Timestamp],
    used_cutoffs: set[pd.Timestamp],
) -> bool:
    """
    Check whether a cutoff is usable.
    """

    # Never use the actual landslide date as a cutoff.
    if cutoff_date in event_dates:
        return False

    # Avoid duplicate grid/cutoff rows.
    if cutoff_date in used_cutoffs:
        return False

    # Four observations must exist before or on the cutoff.
    observations = get_n_latest_observations(
        4,
        cutoff_date,
        available_dates,
    )

    return observations is not None


# ============================================================
# Event-specific cutoff generation
# ============================================================

def sample_cutoff_for_target_class(
    event_date: pd.Timestamp,
    target_class: str,
    event_dates: list[pd.Timestamp],
    available_dates: list[pd.Timestamp],
    used_cutoffs: set[pd.Timestamp],
    rng: random.Random,
) -> pd.Timestamp | None:
    """
    Randomly generate a cutoff such that the specified event
    falls into the requested target window.

    Critically, the requested event must actually be the
    earliest upcoming event from that cutoff.

    This prevents closely spaced landslides from causing
    incorrect event-specific cutoffs.
    """

    min_days, max_days = TARGET_CLASS_RANGES[target_class]

    for _ in range(CUTOFF_SEARCH_ATTEMPTS):

        days_before_event = rng.randint(
            min_days,
            max_days,
        )

        cutoff_date = (
            event_date
            - pd.Timedelta(
                days=days_before_event
            )
        )

        if not is_valid_cutoff(
            cutoff_date,
            available_dates,
            event_dates,
            used_cutoffs,
        ):
            continue

        actual_class, next_event_date = (
            classify_cutoff(
                cutoff_date,
                event_dates,
            )
        )

        if actual_class != target_class:
            continue

        # This is important when two events are close together.
        # We only use this candidate for this event if this
        # event is actually the next event.
        if next_event_date != event_date:
            continue

        return cutoff_date

    return None


def sample_no_event_cutoff(
    event_date: pd.Timestamp,
    event_dates: list[pd.Timestamp],
    available_dates: list[pd.Timestamp],
    used_cutoffs: set[pd.Timestamp],
    rng: random.Random,
) -> pd.Timestamp | None:
    """
    Randomly generate a cutoff near an event that has no
    landslide within the following 28 days.

    Candidates are drawn both before and after the event.
    """

    for _ in range(CUTOFF_SEARCH_ATTEMPTS):

        # Randomly choose whether the candidate is before
        # or after the event.
        if rng.random() < 0.5:

            days_before = rng.randint(
                29,
                LOCAL_CONTEXT_DAYS,
            )

            cutoff_date = (
                event_date
                - pd.Timedelta(
                    days=days_before
                )
            )

        else:

            days_after = rng.randint(
                1,
                LOCAL_CONTEXT_DAYS,
            )

            cutoff_date = (
                event_date
                + pd.Timedelta(
                    days=days_after
                )
            )

        if not is_valid_cutoff(
            cutoff_date,
            available_dates,
            event_dates,
            used_cutoffs,
        ):
            continue

        actual_class, _ = classify_cutoff(
            cutoff_date,
            event_dates,
        )

        if actual_class != (
            "no_landslide_within_next_28_days"
        ):
            continue

        return cutoff_date

    return None


def sample_exploratory_cutoff(
    event_date: pd.Timestamp,
    event_dates: list[pd.Timestamp],
    available_dates: list[pd.Timestamp],
    used_cutoffs: set[pd.Timestamp],
    selected_cutoffs: list[pd.Timestamp],
    class_counts: dict[str, int],
    global_min_date: pd.Timestamp,
    global_max_date: pd.Timestamp,
    rng: random.Random,
) -> pd.Timestamp | None:
    """
    Generate an exploratory cutoff.

    Candidates come from both:
      - local context around the event
      - the entire EGMS time range

    Among valid random candidates, prefer dates that:
      - add a currently underrepresented target class
      - are not too close to already-selected cutoffs
    """

    candidates: list[
        tuple[pd.Timestamp, str]
    ] = []

    for _ in range(CUTOFF_SEARCH_ATTEMPTS):

        if rng.random() < 0.5:

            # Local candidate.
            offset = rng.randint(
                -LOCAL_CONTEXT_DAYS,
                LOCAL_CONTEXT_DAYS,
            )

            candidate = (
                event_date
                + pd.Timedelta(
                    days=offset
                )
            )

        else:

            # Global candidate.
            total_days = (
                global_max_date
                - global_min_date
            ).days

            random_offset = rng.randint(
                0,
                total_days,
            )

            candidate = (
                global_min_date
                + pd.Timedelta(
                    days=random_offset
                )
            )

        if not is_valid_cutoff(
            candidate,
            available_dates,
            event_dates,
            used_cutoffs,
        ):
            continue

        target_class, _ = classify_cutoff(
            candidate,
            event_dates,
        )

        candidates.append(
            (
                candidate,
                target_class,
            )
        )

        if len(candidates) >= 50:
            break

    if not candidates:
        return None

    def score(
        candidate_data: tuple[
            pd.Timestamp,
            str,
        ],
    ) -> float:

        candidate, target_class = candidate_data

        # Fewer existing examples of this target class
        # gets a larger bonus.
        class_balance_score = (
            -class_counts[target_class] * 100.0
        )

        # Encourage temporal diversity.
        if selected_cutoffs:
            minimum_distance = min(
                abs(
                    (
                        candidate
                        - existing
                    ).days
                )
                for existing in selected_cutoffs
            )
        else:
            minimum_distance = LOCAL_CONTEXT_DAYS

        diversity_score = float(
            minimum_distance
        )

        # Small random component keeps selection genuinely
        # random when candidates are otherwise similar.
        random_component = rng.random()

        return (
            class_balance_score
            + diversity_score
            + random_component
        )

    return max(
        candidates,
        key=score,
    )[0]


def generate_cutoffs_for_event(
    event_date: pd.Timestamp,
    uglc_id: int,
    event_dates: list[pd.Timestamp],
    available_dates: list[pd.Timestamp],
    used_cutoffs: set[pd.Timestamp],
    global_min_date: pd.Timestamp,
    global_max_date: pd.Timestamp,
) -> list[pd.Timestamp]:
    """
    Generate approximately CUTOFFS_PER_EVENT cutoffs
    for one UGLC event.

    Strategy:
      1. One random cutoff for each of the four
         future-event windows.
      2. Two random cutoffs that deliberately produce
         the no-event class.
      3. Remaining cutoffs are exploratory and sampled
         from local and global time ranges.

    Duplicate cutoffs are removed at the grid level.
    """

    seed = (
        RANDOM_SEED
        + int(uglc_id) * 1009
    )

    rng = random.Random(seed)

    selected: list[pd.Timestamp] = []

    class_counts = {
        target_class: 0
        for target_class in TARGET_COLUMNS
    }

    # --------------------------------------------------------
    # 1. Force coverage of each future-event window.
    # --------------------------------------------------------

    for target_class in TARGET_CLASS_RANGES:

        cutoff = sample_cutoff_for_target_class(
            event_date=event_date,
            target_class=target_class,
            event_dates=event_dates,
            available_dates=available_dates,
            used_cutoffs=used_cutoffs,
            rng=rng,
        )

        if cutoff is None:
            continue

        selected.append(cutoff)
        used_cutoffs.add(cutoff)
        class_counts[target_class] += 1

    # --------------------------------------------------------
    # 2. Deliberately find no-event cutoffs.
    # --------------------------------------------------------

    for _ in range(NO_EVENT_CUTOFFS):

        cutoff = sample_no_event_cutoff(
            event_date=event_date,
            event_dates=event_dates,
            available_dates=available_dates,
            used_cutoffs=used_cutoffs,
            rng=rng,
        )

        if cutoff is None:
            continue

        selected.append(cutoff)
        used_cutoffs.add(cutoff)

        class_counts[
            "no_landslide_within_next_28_days"
        ] += 1

    # --------------------------------------------------------
    # 3. Exploratory random cutoffs.
    # --------------------------------------------------------

    while len(selected) < CUTOFFS_PER_EVENT:

        if (
            len(selected)
            >= CUTOFFS_PER_EVENT
        ):
            break

        cutoff = sample_exploratory_cutoff(
            event_date=event_date,
            event_dates=event_dates,
            available_dates=available_dates,
            used_cutoffs=used_cutoffs,
            selected_cutoffs=selected,
            class_counts=class_counts,
            global_min_date=global_min_date,
            global_max_date=global_max_date,
            rng=rng,
        )

        if cutoff is None:
            break

        selected.append(cutoff)
        used_cutoffs.add(cutoff)

        target_class, _ = classify_cutoff(
            cutoff,
            event_dates,
        )

        class_counts[target_class] += 1

    return sorted(selected)


# ============================================================
# Negative-grid cutoff generation
# ============================================================

def sample_negative_grid_cutoffs(
    available_dates: list[pd.Timestamp],
    positive_cutoff_pool: list[pd.Timestamp],
    global_min_date: pd.Timestamp,
    global_max_date: pd.Timestamp,
    rng: random.Random,
) -> list[pd.Timestamp]:
    """
    Generate cutoff dates for a non-landslide grid.

    Most dates are sampled from the same cutoff pool that was
    generated around real landslide events.

    Remaining slots are filled with random dates from the
    full EGMS observation period.

    Since the grid has no UGLC event, every valid cutoff has
    the no-event target.
    """

    selected: set[pd.Timestamp] = set()

    shuffled_pool = positive_cutoff_pool.copy()
    rng.shuffle(shuffled_pool)

    # First attempt: use dates already represented in the
    # positive-event temporal sampling.
    for candidate in shuffled_pool:

        if (
            get_n_latest_observations(
                4,
                candidate,
                available_dates,
            )
            is None
        ):
            continue

        selected.add(candidate)

        if len(selected) >= NEGATIVE_CUTOFFS_PER_GRID:
            return sorted(selected)

    # Fallback: genuinely random calendar dates.
    total_days = (
        global_max_date
        - global_min_date
    ).days

    attempts = 0

    while (
        len(selected)
        < NEGATIVE_CUTOFFS_PER_GRID
        and attempts < CUTOFF_SEARCH_ATTEMPTS
    ):

        attempts += 1

        random_offset = rng.randint(
            0,
            total_days,
        )

        candidate = (
            global_min_date
            + pd.Timedelta(
                days=random_offset
            )
        )

        if (
            get_n_latest_observations(
                4,
                candidate,
                available_dates,
            )
            is None
        ):
            continue

        selected.add(candidate)

    return sorted(selected)


# ============================================================
# Target encoding
# ============================================================

def create_target_values(
    target_class: str,
) -> dict[str, int]:
    """
    Convert the multiclass target into one-hot columns.
    """

    return {
        target_column: int(
            target_column == target_class
        )
        for target_column in TARGET_COLUMNS
    }


# ============================================================
# Main
# ============================================================

def main() -> None:

    print("=" * 70)
    print("CREATING MULTICLASS LANDSLIDE DATASET")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Read source header.
    # --------------------------------------------------------

    print()
    print("Reading source header...")

    header = pd.read_csv(
        ALL_DETAILS_FILE,
        nrows=0,
    )

    source_columns = header.columns.tolist()
    source_column_set = set(source_columns)

    # --------------------------------------------------------
    # Find all EGMS date columns.
    # --------------------------------------------------------

    date_to_mean_column = (
        get_mean_date_columns(
            source_columns
        )
    )

    if not date_to_mean_column:
        raise RuntimeError(
            "No mean_YYYYMMDD columns found."
        )

    observation_dates = sorted(
        date_to_mean_column
    )

    mean_date_columns = [
        date_to_mean_column[date]
        for date in observation_dates
    ]

    std_date_columns: list[str | None] = [
        get_std_column(
            date,
            source_column_set,
        )
        for date in observation_dates
    ]

    print(
        f"EGMS dates found: {len(observation_dates):,}"
    )

    print(
        f"First EGMS date: "
        f"{observation_dates[0].date()}"
    )

    print(
        f"Last EGMS date:  "
        f"{observation_dates[-1].date()}"
    )

    # --------------------------------------------------------
    # Validate selected model features.
    # --------------------------------------------------------

    missing_features = [
        column
        for column in STATIC_FEATURE_COLUMNS
        if column not in source_column_set
    ]

    if missing_features:
        raise RuntimeError(
            "Missing model feature columns:\n"
            + "\n".join(missing_features)
        )

    for required_column in [
        "grid_x",
        "grid_y",
        "verdict",
    ]:

        if required_column not in source_column_set:
            raise RuntimeError(
                f"Missing required column: "
                f"{required_column}"
            )

    # --------------------------------------------------------
    # Load UGLC events.
    # --------------------------------------------------------

    print()
    print("Loading UGLC grid-event mapping...")

    events_by_grid = load_events_by_grid()

    print(
        f"Grids with UGLC events: "
        f"{len(events_by_grid):,}"
    )

    total_event_relationships = sum(
        len(events)
        for events in events_by_grid.values()
    )

    print(
        f"Grid-event relationships: "
        f"{total_event_relationships:,}"
    )

    # --------------------------------------------------------
    # Columns to read from the very wide CSV.
    # --------------------------------------------------------

    use_columns = [
        "grid_x",
        "grid_y",
        "verdict",
    ]

    use_columns.extend(
        STATIC_FEATURE_COLUMNS
    )

    use_columns.extend(
        mean_date_columns
    )

    for column in std_date_columns:
        if column is not None:
            use_columns.append(column)

    use_columns = list(
        dict.fromkeys(use_columns)
    )

    print()
    print(
        f"Source columns actually read: "
        f"{len(use_columns):,}"
    )

    # --------------------------------------------------------
    # Dtypes.
    # --------------------------------------------------------

    dtype_map: dict[str, str] = {}

    dtype_map["grid_x"] = "int64"
    dtype_map["grid_y"] = "int64"

    for column in STATIC_FEATURE_COLUMNS:
        dtype_map[column] = "float32"

    for column in mean_date_columns:
        dtype_map[column] = "float32"

    for column in std_date_columns:
        if column is not None:
            dtype_map[column] = "float32"

    dtype_map["verdict"] = "string"

    # --------------------------------------------------------
    # Build a global pool of positive cutoffs.
    #
    # We generate this before processing negative grids.
    # --------------------------------------------------------

    print()
    print("Generating positive-event cutoff pool...")

    positive_cutoff_pool_set: set[pd.Timestamp] = set()

    for grid_key, events in events_by_grid.items():

        event_dates = [
            event_date
            for _, event_date in events
        ]

        # We do not have the EGMS-valid dates per grid yet,
        # so this global pool is generated using the temporal
        # sampling logic later. A broader candidate pool is
        # sufficient here.
        for uglc_id, event_date in events:

            event_seed = (
                RANDOM_SEED
                + int(uglc_id) * 1009
            )

            rng = random.Random(
                event_seed
            )

            # Four target windows.
            for target_class, (
                min_days,
                max_days,
            ) in TARGET_CLASS_RANGES.items():

                for _ in range(25):

                    days_before = rng.randint(
                        min_days,
                        max_days,
                    )

                    candidate = (
                        event_date
                        - pd.Timedelta(
                            days=days_before
                        )
                    )

                    if candidate in event_dates:
                        continue

                    positive_cutoff_pool_set.add(
                        candidate
                    )

                    break

    positive_cutoff_pool = sorted(
        positive_cutoff_pool_set
    )

    print(
        f"Initial positive cutoff pool: "
        f"{len(positive_cutoff_pool):,}"
    )

    # --------------------------------------------------------
    # Global date bounds.
    # --------------------------------------------------------

    global_min_date = observation_dates[0]
    global_max_date = observation_dates[-1]

    # --------------------------------------------------------
    # Prepare output.
    # --------------------------------------------------------

    if OUTPUT_FILE.exists():
        OUTPUT_FILE.unlink()

    output_buffer: list[dict[str, Any]] = []

    output_columns = [
        "grid_x",
        "grid_y",
        "cutoff_date",
        *STATIC_FEATURE_COLUMNS,
        "observation_1_age_at_cutoff",
        "mean_observation_1",
        "std_observation_1",
        "observation_2_age_at_cutoff",
        "mean_observation_2",
        "std_observation_2",
        "observation_3_age_at_cutoff",
        "mean_observation_3",
        "std_observation_3",
        "observation_4_age_at_cutoff",
        "mean_observation_4",
        "std_observation_4",
        "target_class",
        *TARGET_COLUMNS,
    ]

    output_header_written = False

    # --------------------------------------------------------
    # Statistics.
    # --------------------------------------------------------

    total_grids = 0
    positive_grids = 0
    negative_grids = 0

    # Candidate rows generated before missing-value filtering.
    candidate_positive_rows = 0
    candidate_negative_rows = 0

    # Final rows actually written after dropna().
    written_positive_rows = 0
    written_negative_rows = 0

    rows_removed_due_to_missing_values = 0

    insufficient_observation_grids = 0

    written_target_counts = {
        target: 0
        for target in TARGET_COLUMNS
    }

    event_cutoff_counts: list[int] = []

    # --------------------------------------------------------
    # Read the large source CSV in chunks.
    # --------------------------------------------------------

    print()
    print("Processing final grids...")

    reader = pd.read_csv(
        ALL_DETAILS_FILE,
        usecols=use_columns,
        dtype=dtype_map,
        chunksize=1_000,
    )

    for chunk_number, chunk in enumerate(
        reader,
        start=1,
    ):

        print(
            f"  Processing chunk "
            f"{chunk_number:,} "
            f"({len(chunk):,} grids)"
        )

        # Efficient NumPy access to the wide temporal data.
        mean_matrix = chunk[
            mean_date_columns
        ].to_numpy(
            dtype=np.float32,
            copy=False,
        )

        std_matrix = {}

        for column_index, column in enumerate(
            std_date_columns
        ):

            if column is None:
                continue

            std_matrix[column_index] = (
                chunk[column]
                .to_numpy(
                    dtype=np.float32,
                    copy=False,
                )
            )

        static_matrix = chunk[
            STATIC_FEATURE_COLUMNS
        ].to_numpy(
            dtype=np.float32,
            copy=False,
        )

        grid_x_values = chunk[
            "grid_x"
        ].to_numpy()

        grid_y_values = chunk[
            "grid_y"
        ].to_numpy()

        verdict_values = chunk[
            "verdict"
        ].to_numpy()

        # ----------------------------------------------------
        # Process every grid.
        # ----------------------------------------------------

        for row_position in range(
            len(chunk)
        ):

            total_grids += 1

            grid_x = int(
                grid_x_values[row_position]
            )

            grid_y = int(
                grid_y_values[row_position]
            )

            verdict = str(
                verdict_values[row_position]
            ).strip()

            grid_key = (
                grid_x,
                grid_y,
            )

            events = events_by_grid.get(
                grid_key,
                [],
            )

            event_dates = [
                event_date
                for _, event_date in events
            ]

            # ------------------------------------------------
            # Determine dates for which this grid actually
            # contains a valid aggregated EGMS observation.
            # ------------------------------------------------

            mean_values = mean_matrix[
                row_position
            ]

            valid_indices = np.flatnonzero(
                np.isfinite(
                    mean_values
                )
            )

            if len(valid_indices) < 4:

                insufficient_observation_grids += 1
                continue

            available_dates = [
                observation_dates[index]
                for index in valid_indices
            ]

            # ------------------------------------------------
            # Generate cutoffs.
            # ------------------------------------------------

            if verdict == "landslide":

                positive_grids += 1

                used_cutoffs: set[
                    pd.Timestamp
                ] = set()

                all_cutoffs: list[
                    pd.Timestamp
                ] = []

                for uglc_id, event_date in events:

                    event_cutoffs = (
                        generate_cutoffs_for_event(
                            event_date=event_date,
                            uglc_id=uglc_id,
                            event_dates=event_dates,
                            available_dates=available_dates,
                            used_cutoffs=used_cutoffs,
                            global_min_date=global_min_date,
                            global_max_date=global_max_date,
                        )
                    )

                    event_cutoff_counts.append(
                        len(event_cutoffs)
                    )

                    all_cutoffs.extend(
                        event_cutoffs
                    )

            elif verdict == "non_landslide":

                negative_grids += 1

                rng = random.Random(
                    RANDOM_SEED
                    + grid_x * 73856093
                    + grid_y * 19349663
                )

                all_cutoffs = (
                    sample_negative_grid_cutoffs(
                        available_dates=available_dates,
                        positive_cutoff_pool=positive_cutoff_pool,
                        global_min_date=global_min_date,
                        global_max_date=global_max_date,
                        rng=rng,
                    )
                )

            else:
                raise RuntimeError(
                    f"Unexpected verdict "
                    f"'{verdict}' for grid "
                    f"{grid_key}"
                )

            # ------------------------------------------------
            # Build quick lookup for static features.
            # ------------------------------------------------

            static_values = static_matrix[
                row_position
            ]

            static_feature_values = dict(
                zip(
                    STATIC_FEATURE_COLUMNS,
                    static_values,
                )
            )

            # ------------------------------------------------
            # Create model rows.
            # ------------------------------------------------

            for cutoff_date in all_cutoffs:

                n_observations = (
                    get_n_latest_observations(
                        4,
                        cutoff_date,
                        available_dates,
                    )
                )

                if n_observations is None:
                    continue

                target_class, _ = classify_cutoff(
                    cutoff_date,
                    event_dates,
                )

                output_row: dict[str, Any] = {
                    "grid_x": grid_x,
                    "grid_y": grid_y,
                    "cutoff_date": (
                        cutoff_date.strftime(
                            "%Y-%m-%d"
                        )
                    ),
                    **static_feature_values,
                }

                # ------------------------------------------------
                # Add the four observations.
                # ------------------------------------------------

                for observation_number, observation_date in enumerate(
                    n_observations,
                    start=1,
                ):

                    observation_index = (
                        observation_dates.index(
                            observation_date
                        )
                    )

                    observation_age = (
                        cutoff_date
                        - observation_date
                    ).days

                    mean_value = (
                        mean_values[
                            observation_index
                        ]
                    )

                    std_column = std_date_columns[
                        observation_index
                    ]

                    if std_column is None:
                        std_value = np.nan
                    else:
                        std_values = (
                            std_matrix[
                                observation_index
                            ]
                        )

                        std_value = (
                            std_values[
                                row_position
                            ]
                        )

                    output_row[
                        f"observation_{observation_number}_age_at_cutoff"
                    ] = observation_age

                    output_row[
                        f"mean_observation_{observation_number}"
                    ] = mean_value

                    output_row[
                        f"std_observation_{observation_number}"
                    ] = std_value

                # ------------------------------------------------
                # Target.
                # ------------------------------------------------

                output_row[
                    "target_class"
                ] = target_class

                output_row.update(
                    create_target_values(
                        target_class
                    )
                )

                output_buffer.append(
                    output_row
                )

                if verdict == "landslide":
                    candidate_positive_rows += 1
                else:
                    candidate_negative_rows += 1

                # ------------------------------------------------
                # Periodic output.
                # ------------------------------------------------

                if len(output_buffer) >= 5_000:

                    output_df = pd.DataFrame(
                        output_buffer,
                        columns=output_columns,
                    )

                    rows_before_dropna = len(output_df)

                    output_df = output_df.dropna(
                        how="any"
                    )

                    rows_removed_due_to_missing_values += (
                        rows_before_dropna - len(output_df)
                    )

                    if not output_df.empty:

                        # Count the rows that are actually going to disk.
                        written_target_counts.update(
                            {
                                target: (
                                    written_target_counts[target]
                                    + int(output_df[target].sum())
                                )
                                for target in TARGET_COLUMNS
                            }
                        )

                        positive_rows_in_batch = int(
                            (
                                output_df["target_class"]
                                != "no_landslide_within_next_28_days"
                            ).sum()
                        )

                        # Every non-no-landslide row is an actual landslide
                        # prediction-window example.
                        written_positive_rows += (
                            positive_rows_in_batch
                        )

                        written_negative_rows += int(
                            (
                                output_df["target_class"]
                                == "no_landslide_within_next_28_days"
                            ).sum()
                        )

                        output_df.to_csv(
                            OUTPUT_FILE,
                            mode="a",
                            header=(
                                not output_header_written
                            ),
                            index=False,
                        )

                        output_header_written = True

                    output_buffer.clear()

    # --------------------------------------------------------
    # Write remaining rows.
    # --------------------------------------------------------

    if output_buffer:

        output_df = pd.DataFrame(
            output_buffer,
            columns=output_columns,
        )

        rows_before_dropna = len(output_df)

        output_df = output_df.dropna(
            how="any"
        )

        rows_removed_due_to_missing_values += (
            rows_before_dropna - len(output_df)
        )

        if not output_df.empty:

            written_target_counts.update(
                {
                    target: (
                        written_target_counts[target]
                        + int(output_df[target].sum())
                    )
                    for target in TARGET_COLUMNS
                }
            )

            positive_rows_in_batch = int(
                (
                    output_df["target_class"]
                    != "no_landslide_within_next_28_days"
                ).sum()
            )

            written_positive_rows += (
                positive_rows_in_batch
            )

            written_negative_rows += int(
                (
                    output_df["target_class"]
                    == "no_landslide_within_next_28_days"
                ).sum()
            )

            output_df.to_csv(
                OUTPUT_FILE,
                mode="a",
                header=(
                    not output_header_written
                ),
                index=False,
            )

            output_header_written = True

    # --------------------------------------------------------
    # Final statistics.
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("MULTICLASS DATASET COMPLETE")
    print("=" * 70)

    print()
    print(
        f"Input grids:                    "
        f"{total_grids:,}"
    )

    print(
        f"Landslide grids:                "
        f"{positive_grids:,}"
    )

    print(
        f"Non-landslide grids:             "
        f"{negative_grids:,}"
    )

    print(
        f"Candidate positive rows:         "
        f"{candidate_positive_rows:,}"
    )

    print(
        f"Candidate negative rows:         "
        f"{candidate_negative_rows:,}"
    )

    print(
        f"Rows removed due to missing data: "
        f"{rows_removed_due_to_missing_values:,}"
    )

    print(
        f"Final positive rows:             "
        f"{written_positive_rows:,}"
    )

    print(
        f"Final negative rows:             "
        f"{written_negative_rows:,}"
    )

    print(
        f"Final model rows:                "
        f"{written_positive_rows + written_negative_rows:,}"
    )

    print()
    print("Final target distribution:")

    for target_class in TARGET_COLUMNS:

        print(
            f"  {target_class:<42} "
            f"{written_target_counts[target_class]:,}"
        )

    if event_cutoff_counts:

        print()
        print(
            "Cutoffs generated per UGLC event:"
        )

        print(
            f"  Minimum: "
            f"{min(event_cutoff_counts)}"
        )

        print(
            f"  Mean:    "
            f"{np.mean(event_cutoff_counts):.2f}"
        )

        print(
            f"  Maximum: "
            f"{max(event_cutoff_counts)}"
        )

    print()
    print(
        f"Grids skipped because they had "
        f"fewer than four EGMS observations: "
        f"{insufficient_observation_grids:,}"
    )

    print()
    print(
        f"Saved to:\n{OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()