import pandas as pd
import pyarrow.parquet as pq

parquet_file = r"data\final\L2B\grid_dataset\grid_aggregation_final\L2B_with_point_aggregations.parquet"

table = pq.ParquetFile(parquet_file).read_row_group(0)
df = table.slice(0, 1).to_pandas()

df.to_csv(
    "temp/grid_aggregation_final\L2B_with_point_aggregations.csv",
    index=False
)

# pd.read_parquet(
#     r"data\final\L2B\grid_dataset\grid_aggregation_final\L2B_with_point_aggregations.parquet",
# ).to_csv("temp/grid_aggregation_final\L2B_with_point_aggregations.parquet.csv")

# pd.read_parquet(
#     r"data\final\L2B\grid_dataset\grid_aggregation_final\L2B_filtered.parquet"
# ).to_csv("temp/grid_aggregation_final\L2B_filtered.parquet")

# pd.read_parquet(
#     r"data\final\L2B\grid_dataset\_final\L2B_aggregation_temp\product_partials\EGMS_L2a_001_0295_IW3_VV_2020_2024_1.parquet"
# ).to_csv("temp/EGMS_L2a_001_0295_IW3_VV_2020_2024_1.parquet.csv")

# pd.read_parquet(
#     r"data\final\L2B\grid_dataset\grid_aggregation_filtered.parquet"
# ).to_csv("temp/grid_aggregation_filtered.parquet.csv")

# pd.read_parquet(
#     r"data\final\L2B\grid_dataset\grid_aggregation.parquet"
# ).to_csv("temp/grid_aggregation.parquet.csv")

# pd.read_parquet(
#     r"data\final\L2B\grid_dataset\grid_aggregation_parts\reduced_001\part_000000.parquet"
# ).to_csv("temp/reduced_part_000000_temp.csv")

# pd.read_parquet(
#     r"data\final\L2B\grid_dataset\grid_aggregation_parts\reduced_001\part_000001.parquet"
# ).to_csv("temp/reduced_part_000001_temp.csv")

# pd.read_parquet(
#     r"data\final\L2B\grid_dataset\grid_aggregation_parts\reduced_001\part_000002.parquet"
# ).to_csv("temp/reduced_part_000002_temp.csv")

# quit()

# pd.read_parquet(
#     r"data\final\L2B\grid_dataset\grid_aggregation_parts\landslide_000001.parquet"
# ).to_csv("temp/grid_aggr_temp_1.csv")

# pd.read_parquet(
#     r"data\final\L2B\grid_dataset\point_grid_mapping\landslide\part_000001.parquet"
# ).to_csv("temp/grid_map_temp_1.csv")

# pd.read_parquet(
#     r"data\final\L2B\grid_dataset\grid_aggregation_parts\landslide_000002.parquet"
# ).to_csv("temp/grid_aggr_temp_2.csv")

# pd.read_parquet(
#     r"data\final\L2B\grid_dataset\point_grid_mapping\landslide\part_000002.parquet"
# ).to_csv("temp/grid_map_temp_2.csv")