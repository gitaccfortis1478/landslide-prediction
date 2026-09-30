import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


# ============================================================
# Configuration
# ============================================================

UGLC_FILE_PATH = (
    "data/delimiter_fixed_data/UGLC/Final_UGLC_point.csv"
)

MINIMUM_LONGITUDE = -16.54
MAXIMUM_LONGITUDE = 40.0
MINIMUM_LATITUDE = 35.20
MAXIMUM_LATITUDE = 75.58

RELIABILITY_TO_RADIUS_METERS = {
    1: 100.0,
    2: 100.0,
    3: 250.0,
    4: 250.0,
    5: 500.0,
    6: 500.0,
    7: 1000.0,
    8: 1000.0,
    # 9: 5000.0,
}


# ============================================================
# Load UGLC data
# ============================================================

df = pd.read_csv(UGLC_FILE_PATH)

df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
df["RELIABILITY"] = pd.to_numeric(
    df["RELIABILITY"],
    errors="coerce",
)

df = df.dropna(
    subset=[
        "longitude",
        "latitude",
        "RELIABILITY",
    ]
).copy()

df["radius_meters"] = df["RELIABILITY"].map(
    RELIABILITY_TO_RADIUS_METERS
)

df = df.dropna(subset=["radius_meters"]).copy()

print(f"UGLC points plotted: {len(df):,}")


# ============================================================
# Canvas setup
# ============================================================

fig = plt.figure(figsize=(12, 10))

ax = plt.axes(
    projection=ccrs.PlateCarree()
)

ax.set_extent(
    [
        MINIMUM_LONGITUDE,
        MAXIMUM_LONGITUDE,
        MINIMUM_LATITUDE,
        MAXIMUM_LATITUDE,
    ],
    crs=ccrs.PlateCarree(),
)


# ============================================================
# Background
# ============================================================

ax.stock_img()

coastlines = cfeature.NaturalEarthFeature(
    "physical",
    "coastline",
    "10m",
    edgecolor="black",
    facecolor="none",
    linewidth=0.5,
)

borders = cfeature.NaturalEarthFeature(
    "cultural",
    "admin_0_boundary_lines_land",
    "50m",
    edgecolor="#333333",
    facecolor="none",
    linewidth=0.8,
)

ax.add_feature(coastlines)
ax.add_feature(borders)


# ============================================================
# Plot uncertainty circles
# ============================================================

# Cartopy's PlateCarree axes use degrees, while the UGLC
# reliability radius is in meters.
#
# For visualization at European scale, we approximate the
# meter-to-degree conversion using latitude.

for _, row in df.iterrows():

    longitude = row["longitude"]
    latitude = row["latitude"]
    radius_meters = row["radius_meters"]

    # Approximate conversion from metres to degrees.
    latitude_radius = radius_meters / 111_320.0

    longitude_radius = (
        radius_meters
        / (111_320.0 * abs(__import__("math").cos(
            __import__("math").radians(latitude)
        )))
    )

    # matplotlib Ellipse is used because longitude and latitude
    # have different physical scales.
    from matplotlib.patches import Ellipse

    ellipse = Ellipse(
        (
            longitude,
            latitude,
        ),
        width=2 * longitude_radius,
        height=2 * latitude_radius,
        facecolor="crimson",
        edgecolor="crimson",
        alpha=0.08,
        linewidth=0.8,
        transform=ccrs.PlateCarree(),
        zorder=2,
    )

    ax.add_patch(ellipse)


# ============================================================
# Plot UGLC points
# ============================================================

ax.scatter(
    df["longitude"],
    df["latitude"],
    color="crimson",
    marker="o",
    s=20,
    edgecolor="black",
    linewidth=0.4,
    alpha=0.8,
    transform=ccrs.PlateCarree(),
    label="UGLC landslide locations",
    zorder=3,
)


# ============================================================
# Gridlines
# ============================================================

gl = ax.gridlines(
    draw_labels=True,
    dms=True,
    x_inline=False,
    y_inline=False,
)

gl.top_labels = False
gl.right_labels = False

gl.xlabel_style = {
    "size": 9,
    "color": "gray",
}

gl.ylabel_style = {
    "size": 9,
    "color": "gray",
}


# ============================================================
# Legend
# ============================================================

legend_elements = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor="crimson",
        markeredgecolor="black",
        markersize=7,
        label="UGLC landslide location",
    ),
    Patch(
        facecolor="crimson",
        edgecolor="crimson",
        alpha=0.15,
        label="UGLC reliability radius",
    ),
]

ax.legend(
    handles=legend_elements,
    loc="lower left",
    framealpha=0.9,
)


# ============================================================
# Title
# ============================================================

plt.title(
    "European UGLC Landslide Locations and Reliability Radii",
    fontsize=14,
    pad=20,
    weight="bold",
)

plt.tight_layout()
plt.show()