# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # EGMS API demo
#
# We start by setting up some imports. You can install `requests` and `jwt` as follows:
#
#     pip3 install requests
#     pip3 install pyjwt
#

# %%
import sys
import json
import time
import requests
import jwt
import rich
from tqdm import tqdm
from typing import Any, Optional
import pandas as pd
from pathlib import Path
from zipfile import BadZipFile, ZipFile

# %%
from IPython.display import display, HTML

# This forces a max height and enables a vertical scrollbar on long outputs
display(HTML("<style>div.output_scroll { max-height: 300px; overflow-y: scroll; }</style>"))


# %%
def get_current_file_parent_dir() -> Path:
    """Returns the directory of the running .py file or .ipynb notebook."""
    try:
        # If __file__ exists, we are running as a standard script (.py)
        return Path(__file__).resolve().parent
    except NameError:
        # If __file__ throws a NameError, we are in a Jupyter environment (.ipynb)
        # In Jupyter, Path.cwd() reliably targets the notebook's directory by default
        return Path.cwd()


# %%
CURRENT_FILE_PARENT_DIR = get_current_file_parent_dir()

# %%
PROJECT_ROOT = CURRENT_FILE_PARENT_DIR

# %%
UGLC_POINT_FILE_PATH = PROJECT_ROOT / "data" / "delimiter_fixed_data" / "UGLC" / "UGLC_point.csv"

EGMS_DATA_DIR = PROJECT_ROOT / "data" / "downloaded_data" / "EGMS"


# %% [markdown]
# ## Access token
#
# First, you must obtain an API token from the CLMS website. Follow the steps outlined in the [CLMS API documentation](https://eea.github.io/clms-api-docs/authentication.html#login-in-the-clms-website). We will use this API token to obtain a short-lived access token which will grant us access to the EGMS API as well. In the example below, the token is loaded from a file called `token.jwt` located in the same directory as this notebook.

# %%
def get_access_token():
    service_key = json.load(open('token.jwt', 'rb'))
    private_key = service_key['private_key'].encode('utf-8')
    claim_set = {
        "iss": service_key['client_id'],
        "sub": service_key['user_id'],
        "aud": service_key['token_uri'],
        "iat": int(time.time()),
        "exp": int(time.time() + (60 * 60)),
    }
    grant = jwt.encode(claim_set, private_key, algorithm='RS256')
    result = requests.post(service_key["token_uri"], headers={ "Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded" },
            data={ "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "assertion": grant } )
    access_token_info_json = result.json()
    access_token = access_token_info_json.get('access_token')
    return access_token


# %% [markdown]
# #### Obtain access token and configure headers
#
# We use the get_access_token() function to obtain the access token and then configure our request headers to include it. 

# %%
def create_or_update_access_token_and_return_new_headers() -> dict[str, str]:
    access_token = get_access_token()
    headers = {"Authorization" : f"Bearer {access_token}", "Accept" : "application/json"}
    return headers


# %%
headers = create_or_update_access_token_and_return_new_headers()

# %% [markdown]
# ## EGMS API query
#
# Let's build some queries to the API and post them. A query is simply a JSON object containing a set of keys that filter the result set on the server side. The following keys are supported:
#
# - `levels` : **[Required]** Only products from the supplied list of levels are returned
# - `releases` : **[Required]** Only products from the specified list of release(s) are returned
# - `bbox` : Only products overlapping the bounding box are returned. The bounding box is specified as a list of lon, lat coordinates:
#     - `[ [min_lon, min_lat], [max_lon, max_lat] ]`.
#     - The maximum size of the bounding box is 5 degrees in longitude and latitude.
#     - If you specify more than two points, the bounding box is computed as the minimum and maximum longitudes and latitudes of all the supplied points. It is also possible to provide only a single point.
# - `swath` : Only products with the given swath are returned.
#     - Example: `IW1`
# - `burstCycle` or `burst_cycle` : Only products with the given burst cycle are returned
# - `relativeOrbit` or `relative_orbit` : Only products with the given relative orbit are returned
# - `direction` : Only products with the given direction (ascending or descending) are returned.
# - `tileId` : Only products with the given tile ID are returned.
# - `productType` : Only products with the given product type are returned. This filter is usually not needed and is already provided through the `levels` key. However, it may be used to distinguish L3-datasets between `ORTHO-UP` and `ORTHO-EAST`.
# - `id` : If you already have a query ID from a previous query, you may reuse the same query ID here. Note that the query ID returned by the API may change at any time. The query ID is used to download data later, and expires if it is not used to download data.
#
# A list of valid values for levels, releases, swaths, burst cycles, relative orbits, tile IDs, product types and direction can be obtained by calling the respective API endpoints, as illustrated below.

# %%
#api_endpoint = "http://localhost:2008/archive"
api_endpoint = "https://egms.land.copernicus.eu/insar-api/archive"

# Get a list of levels, product releases, swaths, burst cycles, relative orbits and directions
info = { "levels" : requests.get(f"{api_endpoint}/levels", headers=headers).json(),
         "releases" : requests.get(f"{api_endpoint}/releases", headers=headers).json(),
         "swaths" : requests.get(f"{api_endpoint}/swaths", headers=headers).json(),
         "relative_orbits" : requests.get(f"{api_endpoint}/relative_orbits", headers=headers).json(),
         "bursts" : requests.get(f"{api_endpoint}/bursts", headers=headers).json(),
         "directions" : requests.get(f"{api_endpoint}/directions", headers=headers).json(),
         "tile_ids" : requests.get(f"{api_endpoint}/tile_ids", headers=headers).json(),
         "product_types" : requests.get(f"{api_endpoint}/product_types", headers=headers).json()
       }

for key, value in info.items():
    if type(value) == type({}):
        print(f"Error: {value}")
    else:
        print(f"Available {key}: {value[0:5]} {'...' if len(value) > 5 else ''}")


# %% [markdown]
# ## Query types
#
# Queries generally come in two flavors: A query with a bounding box and optional filters, or a query specifying either a burst cycle, relative orbit, swath or a level 3 tile ID. A bounding box query may additionally include any of the filters for burst cycle, relative orbit, swath, direction, tile ID or product type. Remember to always include the levels and releases filters. The filters primarily apply to L2A and L2B products. Queries for L3 products require either a tile ID or a bounding box.
#
# ## Query results
#
# All queries return a JSON object containing the query results. The general format of the result is as follows:
#
# - `status` : A boolean indicating whether the query was successful or not
# - `hits` : A possibly empty list containing the query results
# - `id` : A string that is used when constructing download links
# - `message` : *[Optional]* Typically only provided for queries that fail. May describe what you must do to make the query succeed.
#
# ### Hits
#
# Each object in the `hits` list contains a description of a single dataset. All datasets have the following keys:
#
# - `filename` : The filename of the dataset. This is used when generating links to download the dataset.
# - `filesize` : The size of the (compressed) dataset in bytes.
# - `bbox` : The bounding box of the dataset. Each item in the list is a `[lon, lat]` pair of coordinates.
# - `poly` : A polygon describing the area that the dataset actually covers. The polygon always covers a smaller area than the bounding box.
# - `productLevel` : The product level of the dataset (L2A, L2B or L3)
# - `productType` : The product type. Currently either BASIC, CALIBRATED, ORTHO-EAST or ORTHO-UP.
# - `release` : The release this dataset belongs to.
# - `sub_release` : An integer that increments whenever a dataset is updated.
# - `version` : The dataset version. Obtained by concatenating `release` with `sub_release`.
#
# In addition, datasets may have some of the following properties, depending on product type: `burstId`, `relativeOrbit`, `burstCycle`, `swath`, `polarization`, `direction` and `tileId`. The `burstId` property is a combination of `relativeOrbit`, `burstCycle`, `swath` and `polarization`.

# %%
headers = create_or_update_access_token_and_return_new_headers()

def query_egms_products(
    api_endpoint: str,
    bbox: list[list[float]],
    levels: list[str],
    releases: list[str],
    swath: Optional[str] = None,
    burst_cycle: Optional[str] = None,
    relative_orbit: Optional[str] = None,
    direction: Optional[str] = None,
    tile_id: Optional[str] = None,
    product_type: Optional[str] = None,
    query_id: Optional[str] = None,
) -> dict[str, Any]:
    """
    Query the EGMS archive for products matching the supplied filters.

    Parameters
    ----------
    api_endpoint : str
        Base URL of the EGMS archive API.

    headers : dict[str, str]
        HTTP request headers containing the EGMS authentication token.

    bbox : list[list[float]]
        Geographic bounding box in the form:

            [
                [min_lon, min_lat],
                [max_lon, max_lat]
            ]

        The EGMS API allows a maximum extent of 5 degrees in both
        longitude and latitude.

        The bounding box is used to find EGMS products whose spatial
        coverage overlaps the requested area. It does not directly
        return individual EGMS measurement points.

    levels : list[str]
        EGMS product levels to search.

        Available levels include:

            "L2A" -> Basic
            "L2B" -> Calibrated
            "L3"  -> Ortho

        This parameter is required.

    releases : list[str]
        EGMS releases to search.

        This parameter is required.

        Examples:

            ["2019-2023"]
            ["2020-2024"]

    swath : Optional[str]
        Sentinel-1 swath filter.

        Examples:

            "IW1"
            "IW2"
            "IW3"

    burst_cycle : Optional[str]
        Sentinel-1 burst cycle filter.

        Example:

            "0781"

    relative_orbit : Optional[str]
        Sentinel-1 relative orbit filter.

        Example:

            "037"

    direction : Optional[str]
        Sentinel-1 acquisition direction.

        Valid values:

            "ascending"
            "descending"

    tile_id : Optional[str]
        EGMS L3 tile identifier.

        Example:

            "E40N30"

        This is primarily relevant when querying L3 products.

    product_type : Optional[str]
        EGMS product type filter.

        Examples:

            "BASIC"
            "CALIBRATED"
            "ORTHO-UP"
            "ORTHO-EAST"

        Usually this does not need to be specified because the
        product level already determines the product family.
        It is particularly useful for distinguishing L3 products.

    query_id : Optional[str]
        ID of a previous EGMS query.

        The query ID returned by the API can be reused for
        subsequent operations, particularly downloading products.

    Returns
    -------
    dict[str, Any]
        JSON response returned by the EGMS API.

        Important fields include:

            status
                Whether the query was successful.

            hits
                List of EGMS products matching the query.

            id
                Query ID associated with the result.

            message
                Optional message, usually present when the query fails.

    Notes
    -----
    This function queries the EGMS product archive.

    It does not directly retrieve individual EGMS measurement points.

    The workflow is therefore:

        UGLC region
            ↓
        bounding box
            ↓
        EGMS product query
            ↓
        matching EGMS products
            ↓
        download product
            ↓
        extract actual EGMS measurement points
            ↓
        spatially select points belonging to the UGLC region
    """
    global headers
    
    def send_request_return_py_dict_result(
        request_query: dict[str, Any],
        request_headers: dict[str, str],
    ) -> dict[str, Any]:

        response = requests.post(
            f"{api_endpoint}/search",
            headers=request_headers,
            data=json.dumps(query),
        )

        response.raise_for_status()
        
        result: dict[str, Any] = response.json()

        return result

    # ------------------------------------------------------------
    # Build the query object required by the EGMS API.
    # ------------------------------------------------------------

    query: dict[str, Any] = {
        "id": query_id,
        "bbox": bbox,
        "levels": levels,
        "releases": releases,
    }

    # ------------------------------------------------------------
    # Add optional filters only when they are provided.
    # ------------------------------------------------------------

    if swath is not None:
        query["swath"] = swath

    if burst_cycle is not None:
        query["burstCycle"] = burst_cycle

    if relative_orbit is not None:
        query["relativeOrbit"] = relative_orbit

    if direction is not None:
        query["direction"] = direction

    if tile_id is not None:
        query["tileId"] = tile_id

    if product_type is not None:
        query["productType"] = product_type

    # ------------------------------------------------------------
    # Send the query to the EGMS archive.
    # ------------------------------------------------------------
        
    result = send_request_return_py_dict_result(
        request_query=query,
        request_headers=headers
    )
    

    if (result.get("status") is False):
        print(result)
        print("EGMS authentication appears to have expired. Refreshing access token...")

        headers = create_or_update_access_token_and_return_new_headers()
        print(headers)

        result = send_request_return_py_dict_result(
            request_query=query,
            request_headers=headers
        )
        
        if (result.get("status") is False):
            print("Something seems to have gone wrong")
            print(result)

    return result


# %% [markdown]
# ## Downloading datasets
#
# To download a dataset identified by the query results, you must construct a link to the dataset. The link is constructed as follows:
#
# `api_endpoint` + `/download/` + `filename` + `?id=` + `id`
#
# The `filename` is obtained from a dataset description in the list of hits from the query result, and the `id` is obtained from the `id` field of the query result. Here's an example:

# %%
def get_dataset_download_links(result) -> list[str]:
    links = []
    for hit in result["hits"]:
        link = f"{api_endpoint}/download/{hit['filename']}?id={result['id']}"
        links.append(link)
    return links


# %%
def download_egms_zip_files(urls: list[str], temp_dir: bool = True, redownload_existing_files: bool = False) -> list[Path]:
    BYTES_IN_AN_MB = 1024 * 1024
    
    if temp_dir:
        EGMS_DONWLOAD_DATA_DIR = EGMS_DATA_DIR
    else:
        EGMS_DONWLOAD_DATA_DIR = EGMS_DATA_DIR / "EGMS_UGLC_Points"
        
    
    EGMS_DONWLOAD_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    downloaded_file_paths = []

    for url in urls:
        file_name = url.split("/")[-1].split("?")[0]
        destination = EGMS_DONWLOAD_DATA_DIR / file_name
        temporary_file = destination.with_suffix(destination.suffix + ".tmp")
        
        if destination.exists() and not redownload_existing_files:
            print(f"File already exists, skipping download for: {destination}")
            downloaded_file_paths.append(destination)
            continue

        print(f"Saving {url} to {destination}\n")

        try:
            with requests.get(url, stream=True) as response:
                response.raise_for_status()

                total_size = int(response.headers.get("content-length", 0))

                with temporary_file.open("wb") as f:
                    with tqdm(
                        total = total_size,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=file_name
                    ) as progress:
                        for chunk in response.iter_content(chunk_size=(BYTES_IN_AN_MB)):
                            if chunk:
                                f.write(chunk)
                                progress.update(len(chunk))

            temporary_file.replace(destination)
            downloaded_file_paths.append(destination)

            print(f"Completed downloading {file_name}\n")

        except BaseException as e:
            temporary_file.unlink(missing_ok=True)

            print(f"Failed to download {file_name}: {e}\n")
            
    return downloaded_file_paths

# %%
from pathlib import Path
from zipfile import ZipFile, BadZipFile
import shutil

def extract_egms_zip_files(zip_paths: list[Path]) -> list[Path]:
    """
    Extract multiple EGMS ZIP archives safely using an atomic rename pattern.
    """
    extracted_dirs: list[Path] = []

    for zip_path in zip_paths:
        extract_dir = zip_path.with_suffix("")

        if not zip_path.is_file():
            print(f"ERROR: ZIP file not found: {zip_path}")
            continue

        # If the final directory already exists, it was fully extracted previously
        if extract_dir.exists():
            print(f"Skipped (already extracted): {zip_path.name}")
            extracted_dirs.append(extract_dir)
            continue

        # Use a temporary staging directory to prevent partial extractions
        temp_extract_dir = zip_path.with_suffix(".tmp_extract")

        try:
            # Clean up any leftover temp folder from a previous crash
            if temp_extract_dir.exists():
                shutil.rmtree(temp_extract_dir)

            temp_extract_dir.mkdir(parents=True, exist_ok=True)

            with ZipFile(zip_path, "r") as zip_file:
                zip_file.extractall(temp_extract_dir)

            # Atomically rename temp directory to the final destination upon success
            temp_extract_dir.rename(extract_dir)

            extracted_dirs.append(extract_dir)
            print(f"Extracted: {zip_path.name}")

        except BadZipFile:
            print(f"ERROR: Invalid ZIP file: {zip_path}")

        except OSError as error:
            print(f"ERROR: Could not extract {zip_path}: {error}")

        finally:
            # Ensure the temp staging directory is cleaned up if an error occurred
            if temp_extract_dir.exists():
                shutil.rmtree(temp_extract_dir, ignore_errors=True)

    return extracted_dirs


# %%
def egms_dir_to_csv_file_paths(extracted_dir_paths: list[Path]) -> list[Path]:
    return [
        directory / f"{directory.name}.csv"
        for directory in extracted_dir_paths
    ]


# %%
def download_extract_and_return_egms_csv_file_paths(result: dict[str, Any]) -> list[Path]:
    egms_download_links = get_dataset_download_links(result)

    egms_downloaded_zip_file_paths = download_egms_zip_files(egms_download_links)
    
    egms_extracted_dir_paths = extract_egms_zip_files(egms_downloaded_zip_file_paths)
    
    egms_csv_file_paths = egms_dir_to_csv_file_paths(egms_extracted_dir_paths)
    
    return egms_csv_file_paths


# %%
def get_all_zip_files_from_dir(root_dir: Path) -> list[Path]:
    return list(root_dir.rglob("*.zip"))


# %%
def get_all_csv_files_from_dir(root_dir: Path) -> list[Path]:
    return list(root_dir.rglob("*.csv"))


# %%
def read_uglc_point_data() -> pd.DataFrame:
    df = pd.read_csv(UGLC_POINT_FILE_PATH)
    return df


# %%
from shapely import wkt
from shapely.geometry import Point


def preprocess_uglc_point_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize the UGLC point dataset.

    This function performs data cleaning only. It does not apply the
    geographic, landslide-type, or temporal filters used later in
    filter_uglc_point_data().

    Returns
    -------
    pd.DataFrame
        Cleaned UGLC point dataset with:
        - parsed START DATE and END DATE columns
        - extracted longitude and latitude columns
        - numeric numeric fields
        - missing-value handling for -99999
        - stripped string fields
    """

    df = df.copy()

    # ============================================================
    # Clean string columns
    # ============================================================

    string_columns = [
        "WKT_GEOM",
        "NEW DATASET",
        "OLD DATASET",
        "OLD ID",
        "VERSION",
        "COUNTRY",
        "TYPE",
        "PHYSICAL FACTORS",
        "RECORD TYPE",
        "NOTES",
        "LINK",
    ]

    for column in string_columns:
        if column in df.columns:
            df[column] = df[column].astype("string").str.strip()

    # ============================================================
    # Convert numeric columns
    # ============================================================

    numeric_columns = [
        "ID",
        "ACCURACY",
        "RELIABILITY",
        "FATALITIES",
        "INJURIES",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    # ============================================================
    # Convert UGLC date columns
    #
    # UGLC dates are represented as YYYY/MM/DD, e.g.
    # "1678/01/01" or "2023/12/31".
    #
    # Invalid/unparseable dates become NaT.
    # ============================================================

    date_columns = [
        "START DATE",
        "END DATE",
    ]

    for column in date_columns:
        if column in df.columns:
            df[column] = pd.to_datetime(
                df[column],
                format="%Y/%m/%d",
                errors="coerce",
            )

    # ============================================================
    # Treat UGLC's numeric missing-value sentinel as missing
    #
    # -99999 is used for fields such as FATALITIES and INJURIES.
    # ============================================================

    missing_value_columns = [
        "FATALITIES",
        "INJURIES",
    ]

    for column in missing_value_columns:
        if column in df.columns:
            df.loc[df[column] == -99999, column] = pd.NA

    # ============================================================
    # Extract coordinates from WKT_GEOM
    #
    # Example:
    # POINT (-0.0008405636528011627 51.124182780413314)
    #
    # WKT uses:
    #     POINT (longitude latitude)
    # ============================================================

    def extract_coordinates(
        wkt_geometry: str,
    ) -> tuple[float | None, float | None]:

        if pd.isna(wkt_geometry):
            return None, None

        try:
            geometry = wkt.loads(wkt_geometry)

            if not isinstance(geometry, Point):
                return None, None

            return geometry.x, geometry.y

        except Exception:
            return None, None

    coordinates = df["WKT_GEOM"].apply(extract_coordinates)

    df[["longitude", "latitude"]] = pd.DataFrame(
        coordinates.tolist(),
        index=df.index,
        columns=["longitude", "latitude"],
    )

    # ============================================================
    # Make coordinate columns explicitly numeric
    # ============================================================

    df["longitude"] = pd.to_numeric(
        df["longitude"],
        errors="coerce",
    )

    df["latitude"] = pd.to_numeric(
        df["latitude"],
        errors="coerce",
    )
    
    df.set_index(df['ID'], inplace=True)
    
    df.index.name = 'UGLC_ID'

    return df


# %%
def filter_uglc_point_data(df: pd.DataFrame) -> pd.DataFrame:
    JAN_1_2020 = pd.Timestamp("2020-01-01")
    
    LANDSLIDE_TYPES_TO_CONSIDER = [
        'rotational sliding',
        'translational sliding',
        'rock slide',
        'rock fall',
        'debris flow',
        'earth flow',
        'soil creep',
        'earth slide',
        'mud slide',
        'mud flow',
        'earth spreading',
        'rock spreading',
        'complex',
        'ND'
    ]
    
    EUROPEAN_COUNTRIES = [
        "Albania",
        "Andorra",
        "Austria",
        "Belarus",
        "Belgium",
        "Bosnia and Herzegovina",
        "Bulgaria",
        "Croatia",
        "Cyprus",
        "Czech Republic",
        "Denmark",
        "Estonia",
        "Finland",
        "France",
        "Germany",
        "Greece",
        "Hungary",
        "Iceland",
        "Ireland",
        "Italy",
        "Kosovo",
        "Latvia",
        "Liechtenstein",
        "Lithuania",
        "Luxembourg",
        "Malta",
        "Moldova",
        "Monaco",
        "Montenegro",
        "Netherlands",
        "North Macedonia",
        "Norway",
        "Poland",
        "Portugal",
        "Romania",
        "Russia",
        "San Marino",
        "Serbia",
        "Slovakia",
        "Slovenia",
        "Spain",
        "Sweden",
        "Switzerland",
        "Turkey",
        "Ukraine",
        "United Kingdom",
        "Vatican City"
    ]

    eur_df = df[df["COUNTRY"].isin(EUROPEAN_COUNTRIES)]
    
    valid_eur_landslides = eur_df[(eur_df["TYPE"].isin(LANDSLIDE_TYPES_TO_CONSIDER))]
    
    valid_eur_landslides_after_2020 = valid_eur_landslides[
        valid_eur_landslides["START DATE"] > JAN_1_2020
    ]
    
    return valid_eur_landslides_after_2020


# %%
RELIABILITY_TO_RADIUS_METERS: dict[int, float] = {
    1: 100.0,
    2: 100.0,
    3: 250.0,
    4: 250.0,
    5: 500.0,
    6: 500.0,
    7: 1000.0,
    8: 1000.0,
}


# %%
def get_reliability_radius_meters(
    reliability: int,
) -> Optional[float]:
    """
    Return the spatial uncertainty radius in metres for a UGLC
    reliability class.

    Reliability classes 1-8 have defined upper spatial limits.
    Classes 9 and 10 return None because they do not provide a
    suitable finite radius for this workflow.
    """

    return RELIABILITY_TO_RADIUS_METERS.get(reliability)


# %%
from shapely.geometry import Point, Polygon
from pyproj import CRS, Transformer


# %%
def create_uglc_search_region(
    longitude: float,
    latitude: float,
    radius_meters: float,
) -> tuple[Polygon, CRS]:
    """
    Create a circular search region around a UGLC point.

    The circle is constructed in a local UTM coordinate system so
    that the radius is expressed in metres.

    Returns
    -------
    tuple[Polygon, CRS]
        The circular polygon and the projected CRS used to create it.
    """

    # Determine the appropriate UTM zone for the point.
    normalized_lon = (longitude + 180) % 360 - 180
    utm_zone = int((normalized_lon + 180) // 6) + 1

    if latitude >= 0:
        epsg_code = 32600 + utm_zone
    else:
        epsg_code = 32700 + utm_zone

    utm_crs = CRS.from_epsg(epsg_code)

    transformer_to_utm = Transformer.from_crs(
        "EPSG:4326",
        utm_crs,
        always_xy=True,
    )

    x, y = transformer_to_utm.transform(
        longitude,
        latitude,
    )

    point = Point(x, y)

    search_region = point.buffer(
        radius_meters,
        quad_segs=16,
    )

    return search_region, utm_crs


# %%
def get_egms_bbox_from_region(
    region: Polygon,
    region_crs: CRS,
) -> list[list[float]]:
    """
    Convert a projected UGLC search region into the WGS84 bounding
    box required by the EGMS API.

    Returns
    -------
    list[list[float]]
        Bounding box in the EGMS format:

        [
            [min_lon, min_lat],
            [max_lon, max_lat]
        ]
    """

    transformer_to_wgs84 = Transformer.from_crs(
        region_crs,
        "EPSG:4326",
        always_xy=True,
    )

    min_x, min_y, max_x, max_y = region.bounds

    min_lon, min_lat = transformer_to_wgs84.transform(
        min_x,
        min_y,
    )

    max_lon, max_lat = transformer_to_wgs84.transform(
        max_x,
        max_y,
    )

    bbox: list[list[float]] = [
        [min_lon, min_lat],
        [max_lon, max_lat],
    ]

    return bbox


# %%
def query_egms_products_for_uglc_point(
    uglc_record: pd.Series,
    api_endpoint: str,
    headers: dict[str, str],
    levels: list[str],
    releases: list[str],
) -> Optional[dict[str, Any]]:
    """
    Query EGMS products covering the spatial uncertainty region
    of one UGLC point.
    """

    longitude = float(uglc_record["longitude"])
    latitude = float(uglc_record["latitude"])
    reliability = int(uglc_record["RELIABILITY"])

    radius_meters = get_reliability_radius_meters(
        reliability
    )

    if radius_meters is None:
        return None

    region, region_crs = create_uglc_search_region(
        longitude=longitude,
        latitude=latitude,
        radius_meters=radius_meters,
    )

    bbox = get_egms_bbox_from_region(
        region=region,
        region_crs=region_crs,
    )

    return query_egms_products(
        api_endpoint=api_endpoint,
        bbox=bbox,
        levels=levels,
        releases=releases,
    )


# %%
def egms_hit_intersects_uglc_region(
    hit: dict[str, Any],
    uglc_region: Polygon,
    uglc_region_crs: CRS,
) -> bool:
    """
    Determine whether an EGMS product's actual coverage polygon
    intersects the UGLC spatial uncertainty region.
    """

    egms_polygon = Polygon(hit["poly"])

    transformer = Transformer.from_crs(
        "EPSG:4326",
        uglc_region_crs,
        always_xy=True,
    )

    projected_coordinates = [
        transformer.transform(longitude, latitude)
        for longitude, latitude in egms_polygon.exterior.coords
    ]

    projected_egms_polygon = Polygon(
        projected_coordinates
    )

    return projected_egms_polygon.intersects(
        uglc_region
    )


# %%
def filter_egms_hits_by_uglc_region(
    result: dict[str, Any],
    uglc_region: Polygon,
    uglc_region_crs: CRS,
) -> list[dict[str, Any]]:
    """
    Return EGMS products whose actual coverage polygon intersects
    the UGLC spatial uncertainty region.
    """

    relevant_hits: list[dict[str, Any]] = []

    for hit in result.get("hits", []):
        if egms_hit_intersects_uglc_region(
            hit=hit,
            uglc_region=uglc_region,
            uglc_region_crs=uglc_region_crs,
        ):
            relevant_hits.append(hit)

    return relevant_hits


# %%
def save_egms_product_metadata(
    hits: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """
    Save metadata for the EGMS products selected for download.
    """
    metadata = pd.DataFrame(hits)

    metadata.to_csv(
        output_path,
        index=False,
    )


# %%
def download_egms_data_for_all_uglc_points(
    uglc_data: pd.DataFrame,
    api_endpoint: str,
    headers: dict[str, str],
    levels: list[str],
    releases: list[str],
) -> None:
    """
    Query and download EGMS products for all UGLC points.

    For each UGLC point:
        1. Determine its spatial uncertainty radius from RELIABILITY.
        2. Create the corresponding search region.
        3. Query EGMS products using the region's bounding box.
        4. Filter products by their actual coverage polygon.
        5. Download the relevant EGMS ZIP files.

    The process is designed to continue if an individual UGLC point
    or EGMS product fails.

    Existing downloaded ZIP files are skipped by
    download_egms_zip_files().

    Parameters
    ----------
    uglc_data:
        Preprocessed and filtered UGLC point dataframe.

    api_endpoint:
        EGMS API endpoint.

    headers:
        Authentication headers for the EGMS API.

    levels:
        EGMS product levels to query, e.g. ["L2A"].

    releases:
        EGMS releases to query, e.g. ["2020-2024"].
    """

    # ------------------------------------------------------------
    # Logging setup
    # ------------------------------------------------------------

    EGMS_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_file_path = EGMS_DATA_DIR / "uglc_egms_download_log.txt"

    def log(message: str) -> None:
        timestamp = pd.Timestamp.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        log_message = f"[{timestamp}] {message}"

        print(log_message)

        with log_file_path.open(
            "a",
            encoding="utf-8",
        ) as log_file:
            log_file.write(log_message + "\n")

    # ------------------------------------------------------------
    # Overall counters
    # ------------------------------------------------------------
    
    mapping_file_path = (
        EGMS_DATA_DIR
        / "uglc_egms_product_mapping.csv"
    )

    total_points = len(uglc_data)

    successful_points = 0
    failed_points = 0
    points_without_products = 0

    total_products_found = 0
    total_products_downloaded = 0

    log("============================================================")
    log("Starting EGMS download process")
    log(f"UGLC points to process: {total_points}")
    log(f"EGMS levels: {levels}")
    log(f"EGMS releases: {releases}")
    log("============================================================")

    # ------------------------------------------------------------
    # Process every UGLC point
    # ------------------------------------------------------------

    for point_number, (index, uglc_record) in enumerate(
        uglc_data.iterrows(),
        start=1,
    ):

        log(f"\n------------------------------------------------------------")

        log(
            f"Processing UGLC point "
            f"{point_number}/{total_points} "
            f"(dataframe index: {index})"
        )

        try:
            # ----------------------------------------------------
            # Extract UGLC information
            # ----------------------------------------------------

            uglc_id = uglc_record.get(
                "ID",
                index,
            )

            longitude = float(
                uglc_record["longitude"]
            )

            latitude = float(
                uglc_record["latitude"]
            )

            reliability = int(
                uglc_record["RELIABILITY"]
            )

            radius_meters = (
                get_reliability_radius_meters(
                    reliability
                )
            )

            if radius_meters is None:
                log(
                    f"SKIPPED: UGLC ID {uglc_id} has "
                    f"unsupported reliability class "
                    f"{reliability}."
                )

                continue

            log(
                f"UGLC ID: {uglc_id}"
            )

            log(
                f"Coordinates: "
                f"({longitude}, {latitude})"
            )

            log(
                f"Reliability: {reliability}"
            )

            log(
                f"Search radius: "
                f"{radius_meters} m"
            )

            # ----------------------------------------------------
            # Create UGLC search region
            # ----------------------------------------------------

            region, region_crs = (
                create_uglc_search_region(
                    longitude=longitude,
                    latitude=latitude,
                    radius_meters=radius_meters,
                )
            )

            # ----------------------------------------------------
            # Query EGMS
            # ----------------------------------------------------

            log(
                "Querying EGMS..."
            )

            result = (
                query_egms_products_for_uglc_point(
                    uglc_record=uglc_record,
                    api_endpoint=api_endpoint,
                    headers=headers,
                    levels=levels,
                    releases=releases,
                )
            )

            if result is None:
                log(
                    "SKIPPED: No EGMS result returned."
                )

                points_without_products += 1
                continue

            api_hits = result.get(
                "hits",
                [],
            )

            log(
                f"EGMS API returned "
                f"{len(api_hits)} products."
            )

            # ----------------------------------------------------
            # Filter products using actual EGMS coverage polygons
            # ----------------------------------------------------

            relevant_hits = (
                filter_egms_hits_by_uglc_region(
                    result=result,
                    uglc_region=region,
                    uglc_region_crs=region_crs,
                )
            )

            number_of_relevant_products = len(
                relevant_hits
            )

            total_products_found += (
                number_of_relevant_products
            )

            log(
                f"Relevant EGMS products: "
                f"{number_of_relevant_products}"
            )

            if not relevant_hits:
                log(
                    "No EGMS product coverage intersects "
                    "the UGLC search region."
                )

                points_without_products += 1
                successful_points += 1

                continue

            # ----------------------------------------------------
            # Build a result containing only relevant hits
            #
            # This allows the existing
            # get_dataset_download_links()
            # function to be used unchanged.
            # ----------------------------------------------------

            filtered_result = {
                "hits": relevant_hits,
                "id": result["id"],
            }

            # ----------------------------------------------------
            # Get download links
            # ----------------------------------------------------

            download_links = (
                get_dataset_download_links(
                    filtered_result
                )
            )
            
            egms_zip_names = [
                url.split("/")[-1].split("?")[0]
                for url in download_links
            ]
            
            mapping_rows = pd.DataFrame(
                {
                    "uglc_id": [uglc_id] * len(egms_zip_names),
                    "uglc_dataframe_index": [index] * len(egms_zip_names),
                    "egms_zip_name": egms_zip_names,
                }
            )

            mapping_rows.to_csv(
                mapping_file_path,
                mode="a",
                header=not mapping_file_path.exists(),
                index=False,
            )

            log(
                f"Preparing to download "
                f"{len(download_links)} EGMS ZIP files."
            )

            # ----------------------------------------------------
            # Download EGMS products
            # ----------------------------------------------------

            downloaded_paths = (
                download_egms_zip_files(
                    download_links,
                    temp_dir=False
                )
            )

            total_products_downloaded += len(downloaded_paths)

            log(
                f"Successfully available ZIP files: "
                f"{len(downloaded_paths)}/"
                f"{len(download_links)}"
            )

            # ----------------------------------------------------
            # Determine point status
            # ----------------------------------------------------

            if len(downloaded_paths) == len(download_links):
                successful_points += 1

                log(
                    f"SUCCESS: Completed UGLC ID "
                    f"{uglc_id}."
                )

            else:
                failed_points += 1

                log(
                    f"PARTIAL FAILURE: UGLC ID "
                    f"{uglc_id}. "
                    f"{len(downloaded_paths)}/"
                    f"{len(download_links)} products "
                    f"available."
                )

        except Exception as error:
            # ----------------------------------------------------
            # Failure of one UGLC point must not stop the entire
            # 553-point process.
            # ----------------------------------------------------

            failed_points += 1

            log(
                f"FAILED UGLC point "
                f"{point_number}/{total_points} "
                f"(dataframe index: {index})"
            )

            log(
                f"{type(error).__name__}: {error}"
            )

            log(
                "Continuing with the next UGLC point."
            )

            continue

    # ------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------

    log(
        "\n============================================================"
    )

    log(
        "EGMS download process finished."
    )

    log(
        f"Total UGLC points: "
        f"{total_points}"
    )

    log(
        f"Successfully processed: "
        f"{successful_points}"
    )

    log(
        f"Failed/partially failed: "
        f"{failed_points}"
    )

    log(
        f"Points without relevant EGMS products: "
        f"{points_without_products}"
    )

    log(
        f"Relevant EGMS products found: "
        f"{total_products_found}"
    )

    log(
        f"ZIP files successfully available: "
        f"{total_products_downloaded}"
    )

    log(
        "============================================================"
    )


# %%
uglc_point_data = filter_uglc_point_data(
    preprocess_uglc_point_data(
        read_uglc_point_data()
    )
)

# %%
FINAL_UGLC_POINT_FILE_PATH = PROJECT_ROOT / "data" / "delimiter_fixed_data" / "UGLC" / "Final_UGLC_point.csv"

uglc_point_data.to_csv(FINAL_UGLC_POINT_FILE_PATH, index=True)

# %%
uglc_point_data

# %%
download_egms_data_for_all_uglc_points(
    uglc_data=uglc_point_data,
    api_endpoint=api_endpoint,
    headers=headers,
    levels=["L2A"],
    releases=["2020-2024"],
)

# %%
EGMS_UGLC_POINTS_DIR = EGMS_DATA_DIR / "EGMS_UGLC_Points"

# %%
all_egms_uglc_zip_files = get_all_zip_files_from_dir(EGMS_UGLC_POINTS_DIR)

extract_egms_zip_files(all_egms_uglc_zip_files)

# %%
all_egms_uglc_csv_files = get_all_csv_files_from_dir(EGMS_UGLC_POINTS_DIR)

# %%
len(all_egms_uglc_zip_files)

# %%
len(all_egms_uglc_csv_files)

# %%
assert False

# %% [markdown]
# # Debug Space

# %%
uglc_record = uglc_point_data.loc[3346]
print("UGLC ID:", uglc_record["ID"])
print("Country:", uglc_record["COUNTRY"])
print("Longitude:", uglc_record["longitude"])
print("Latitude:", uglc_record["latitude"])
print("Reliability:", uglc_record["RELIABILITY"])
print(
    "Radius:",
    get_reliability_radius_meters(
        int(uglc_record["RELIABILITY"])
    ),
)

# %%
region, region_crs = create_uglc_search_region(
    longitude=float(uglc_record["longitude"]),
    latitude=float(uglc_record["latitude"]),
    radius_meters=get_reliability_radius_meters(
        int(uglc_record["RELIABILITY"])
    ),
)

bbox = get_egms_bbox_from_region(
    region=region,
    region_crs=region_crs,
)

print("EGMS bbox:")
print(bbox)

# %%
raw_result = query_egms_products(
    api_endpoint=api_endpoint,
    bbox=bbox,
    levels=["L2A"],
    releases=["2020-2024"],
)

print("Query ID:", raw_result.get("id"))
print("Number of hits:", len(raw_result.get("hits", [])))
print("Raw result:")
display(raw_result)

# %%
print(headers.keys())

# %%
for key, value in headers.items():
    if key.lower() == "authorization":
        print(
            key,
            value[:30] + "..." if value else value
        )
    else:
        print(key, value)

# %%
assert False

# %%
uglc_record = uglc_point_data.iloc[0]

longitude = float(uglc_record["longitude"])
latitude = float(uglc_record["latitude"])
reliability = int(uglc_record["RELIABILITY"])

# radius_meters = get_reliability_radius_meters(
#     reliability
# )

radius_meters = get_reliability_radius_meters(reliability)

print("UGLC ID:", uglc_record["ID"])
print("Longitude:", longitude)
print("Latitude:", latitude)
print("Reliability:", reliability)
print("Radius:", radius_meters)

# %%
uglc_record = uglc_point_data.iloc[0]

result = query_egms_products_for_uglc_point(
    uglc_record=uglc_record,
    api_endpoint=api_endpoint,
    headers=headers,
    levels=["L2A"],
    releases=["2020-2024"],
)

display(result)

# %%
bbox: list[list[float]] = [
    [3.5652673514508684, 48.99586980500084],
    [5.655334370641719, 50.59849181002919],
]

result = query_egms_products(
    api_endpoint=api_endpoint,
    bbox=bbox,
    levels=["L2A"],
    releases=["2020-2024"],
)

display(result)

# %%
# download_extract_and_return_egms_csv_file_paths(result)

# %%
egms_csv_file_paths = get_all_csv_files_from_dir(EGMS_DATA_DIR)

# %%
display(egms_csv_file_paths)
