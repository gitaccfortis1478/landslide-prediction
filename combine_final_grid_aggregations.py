from pathlib import Path
from typing import Literal
import duckdb
import current_data_details


# ============================================================
# Configuration
# ============================================================

LEVEL: Literal["L2A", "L2B", "L3"] = current_data_details.LEVEL

POINT_AGGREGATION_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "grid_aggregation_final_with_point_aggregations.parquet"
)

FILTERED_GRID_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "grid_aggregation_final_filtered.parquet"
)

OUTPUT_FILE = (
    current_data_details.PROJECT_ROOT
    / "data"
    / "final"
    / LEVEL
    / "grid_dataset"
    / "all_details_of_final_grids.csv"
)


# ============================================================
# Type-safe DuckDB helpers
# ============================================================

def fetch_scalar(
    con: duckdb.DuckDBPyConnection,
    query: str,
) -> object:
    """
    Execute a query expected to return exactly one row and
    return its first column.

    Raises RuntimeError if DuckDB returns no row.
    """
    row = con.execute(query).fetchone()

    if row is None:
        raise RuntimeError(
            "DuckDB query returned no rows when one was expected."
        )

    return row[0]


def fetch_int(
    con: duckdb.DuckDBPyConnection,
    query: str,
) -> int:
    """
    Execute a scalar DuckDB query expected to return an integer.
    """
    value = fetch_scalar(con, query)

    if not isinstance(value, int):
        raise TypeError(
            f"Expected DuckDB query to return int, "
            f"got {type(value).__name__}: {value!r}"
        )

    return value


# ============================================================
# Main
# ============================================================

def main() -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("Starting DuckDB...")

    con = duckdb.connect()

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    con.execute("SET memory_limit = '4GB'")
    con.execute("SET threads = 4")

    # --------------------------------------------------------
    # Inspect filtered grid file
    # --------------------------------------------------------

    print()
    print("Inspecting filtered grid file...")

    filtered_count = fetch_int(
        con,
        f"""
        SELECT COUNT(*)
        FROM read_parquet('{FILTERED_GRID_FILE.as_posix()}')
        """,
    )

    print(f"Filtered grids: {filtered_count:,}")

    # --------------------------------------------------------
    # Inspect point aggregation file
    # --------------------------------------------------------

    print()
    print("Inspecting point aggregation file...")

    point_count = fetch_int(
        con,
        f"""
        SELECT COUNT(*)
        FROM read_parquet('{POINT_AGGREGATION_FILE.as_posix()}')
        """,
    )

    print(f"Point-aggregation grids: {point_count:,}")

    # --------------------------------------------------------
    # Check uniqueness of filtered grid keys
    # --------------------------------------------------------

    print()
    print("Checking filtered grid-key uniqueness...")

    duplicate_filtered = fetch_int(
        con,
        f"""
        SELECT COUNT(*)
        FROM (
            SELECT
                grid_x,
                grid_y
            FROM read_parquet('{FILTERED_GRID_FILE.as_posix()}')
            GROUP BY grid_x, grid_y
            HAVING COUNT(*) > 1
        ) AS duplicates
        """,
    )

    if duplicate_filtered > 0:
        raise ValueError(
            f"Filtered grid file contains "
            f"{duplicate_filtered:,} duplicate grid keys."
        )

    # --------------------------------------------------------
    # Check uniqueness of point aggregation grid keys
    # --------------------------------------------------------

    print("Checking point aggregation grid-key uniqueness...")

    duplicate_point = fetch_int(
        con,
        f"""
        SELECT COUNT(*)
        FROM (
            SELECT
                grid_x,
                grid_y
            FROM read_parquet('{POINT_AGGREGATION_FILE.as_posix()}')
            GROUP BY grid_x, grid_y
            HAVING COUNT(*) > 1
        ) AS duplicates
        """,
    )

    if duplicate_point > 0:
        raise ValueError(
            f"Point aggregation file contains "
            f"{duplicate_point:,} duplicate grid keys."
        )

    print("Grid keys are unique in both files.")

    # --------------------------------------------------------
    # Determine columns
    # --------------------------------------------------------

    print()
    print("Determining columns to add...")

    filtered_columns = con.execute(
        f"""
        DESCRIBE SELECT *
        FROM read_parquet('{FILTERED_GRID_FILE.as_posix()}')
        """
    ).fetchall()

    point_columns = con.execute(
        f"""
        DESCRIBE SELECT *
        FROM read_parquet('{POINT_AGGREGATION_FILE.as_posix()}')
        """
    ).fetchall()

    filtered_column_names: set[str] = {
        row[0]
        for row in filtered_columns
    }

    grid_keys: set[str] = {
        "grid_x",
        "grid_y",
    }

    columns_to_add: list[str] = [
        row[0]
        for row in point_columns
        if row[0] in grid_keys
        or row[0] not in filtered_column_names
    ]

    added_columns: list[str] = [
        column
        for column in columns_to_add
        if column not in grid_keys
    ]

    print(
        "Point-aggregation columns being added: "
        f"{len(added_columns):,}"
    )

    # --------------------------------------------------------
    # Build SELECT list
    # --------------------------------------------------------

    filtered_select = "f.*"

    point_select = ",\n".join(
        f'p."{column}"'
        for column in added_columns
    )

    if point_select:
        select_clause = f"""
            {filtered_select},
            {point_select}
        """
    else:
        select_clause = filtered_select

    # --------------------------------------------------------
    # Perform LEFT JOIN
    # --------------------------------------------------------

    print()
    print("Performing 1:1 left join...")
    print(f"Writing directly to: {OUTPUT_FILE}")

    con.execute(
        f"""
        COPY (
            SELECT
                {select_clause}
            FROM read_parquet('{FILTERED_GRID_FILE.as_posix()}') AS f
            LEFT JOIN read_parquet('{POINT_AGGREGATION_FILE.as_posix()}') AS p
                ON f.grid_x = p.grid_x
                AND f.grid_y = p.grid_y
        )
        TO '{OUTPUT_FILE.as_posix()}'
        (
            FORMAT CSV,
            HEADER TRUE
        )
        """
    )

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    print()
    print("Merge complete.")

    final_count = fetch_int(
        con,
        f"""
        SELECT COUNT(*)
        FROM read_csv_auto('{OUTPUT_FILE.as_posix()}')
        """,
    )

    print(f"Final grids: {final_count:,}")

    if final_count != filtered_count:
        raise RuntimeError(
            "Final row count changed during merge. "
            "This should not happen with a left one-to-one merge."
        )

    # --------------------------------------------------------
    # Save complete
    # --------------------------------------------------------

    print()
    print("Done.")
    print(f"Saved: {OUTPUT_FILE}")
    print(f"Rows: {final_count:,}")

    con.close()


if __name__ == "__main__":
    main()
