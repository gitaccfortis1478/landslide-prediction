import pandas as pd

pd.read_parquet(
    r"data\final\grid_dataset\grid_aggregation_filtered.parquet"
).to_csv("temp/grid_aggregation_filtered.parquet.csv")

# pd.read_parquet(
#     r"data\final\grid_dataset\grid_aggregation.parquet"
# ).to_csv("temp/grid_aggregation.parquet.csv")

# pd.read_parquet(
#     r"data\final\grid_dataset\grid_aggregation_parts\reduced_001\part_000000.parquet"
# ).to_csv("temp/reduced_part_000000_temp.csv")

# pd.read_parquet(
#     r"data\final\grid_dataset\grid_aggregation_parts\reduced_001\part_000001.parquet"
# ).to_csv("temp/reduced_part_000001_temp.csv")

# pd.read_parquet(
#     r"data\final\grid_dataset\grid_aggregation_parts\reduced_001\part_000002.parquet"
# ).to_csv("temp/reduced_part_000002_temp.csv")

# quit()

# pd.read_parquet(
#     r"data\final\grid_dataset\grid_aggregation_parts\landslide_000001.parquet"
# ).to_csv("temp/grid_aggr_temp_1.csv")

# pd.read_parquet(
#     r"data\final\grid_dataset\point_grid_mapping\landslide\part_000001.parquet"
# ).to_csv("temp/grid_map_temp_1.csv")

# pd.read_parquet(
#     r"data\final\grid_dataset\grid_aggregation_parts\landslide_000002.parquet"
# ).to_csv("temp/grid_aggr_temp_2.csv")

# pd.read_parquet(
#     r"data\final\grid_dataset\point_grid_mapping\landslide\part_000002.parquet"
# ).to_csv("temp/grid_map_temp_2.csv")