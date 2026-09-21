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
access_token = get_access_token()
headers = {"Authorization" : f"Bearer {access_token}", "Accept" : "application/json"}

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
def query_egms_products(
    api_endpoint: str,
    headers: dict[str, str],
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

    response = requests.post(
        f"{api_endpoint}/search",
        headers=headers,
        data=json.dumps(query),
    )

    # Convert the JSON response into a Python dictionary.
    result: dict[str, Any] = response.json()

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
def download_egms_zip_files(urls: list[str]) -> list[Path]:
    BYTES_IN_AN_MB = 1024 * 1024

    EGMS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    downloaded_file_paths = []

    for url in urls:
        file_name = url.split("/")[-1].split("?")[0]
        destination = EGMS_DATA_DIR / file_name
        temporary_file = destination.with_suffix(destination.suffix + ".tmp")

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
def extract_egms_zip_files(zip_paths: list[Path]) -> list[Path]:
    """
    Extract multiple EGMS ZIP archives.

    Each ZIP archive is extracted into a directory with the same name
    as the ZIP file, without the `.zip` suffix.

    Parameters
    ----------
    zip_paths:
        Paths to the EGMS ZIP archives to extract.

    Returns
    -------
    list[Path]
        Paths to the directories where the ZIP archives were extracted.
        Failed extractions are not included in the returned list.
    """
    extracted_dirs: list[Path] = []

    for zip_path in zip_paths:
        extract_dir = zip_path.with_suffix("")

        if not zip_path.is_file():
            print(f"ERROR: ZIP file not found: {zip_path}")
            continue

        try:
            extract_dir.mkdir(parents=True, exist_ok=True)

            with ZipFile(zip_path, "r") as zip_file:
                zip_file.extractall(extract_dir)

            extracted_dirs.append(extract_dir)
            print(f"Extracted: {zip_path.name}")

        except BadZipFile:
            print(f"ERROR: Invalid ZIP file: {zip_path}")

        except OSError as error:
            print(f"ERROR: Could not extract {zip_path}: {error}")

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

    egms_downloaded_zip_file_paths = download_egms_zip_files(egms_download_links[:1])
    
    egms_extracted_dir_paths = extract_egms_zip_files(egms_downloaded_zip_file_paths)
    
    egms_csv_file_paths = egms_dir_to_csv_file_paths(egms_extracted_dir_paths)
    
    return egms_csv_file_paths


# %%
def get_all_csv_files_from_dir(root_dir: Path) -> list[Path]:
    return list(root_dir.rglob("*.csv"))


# %%
def read_uglc_point_data() -> pd.DataFrame:
    df = pd.read_csv(UGLC_POINT_FILE_PATH)
    return df


# %%
def filter_uglc_point_data(df: pd.DataFrame) -> pd.DataFrame:
    JAN_1_2020_YYYY_MM_DD_STRING = "2020/01/01"
    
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
    
    after_2020_valid_eur_landslides = valid_eur_landslides[valid_eur_landslides["START DATE"] > JAN_1_2020_YYYY_MM_DD_STRING]
    
    return after_2020_valid_eur_landslides


# %%
def preprocess_uglc_point_data(df: pd.DataFrame):
    pass


# %%
uglc_point_data = read_uglc_point_data()

# %%
bbox: list[list[float]] = [
    [3.5652673514508684, 48.99586980500084],
    [5.655334370641719, 50.59849181002919],
]

result = query_egms_products(
    api_endpoint=api_endpoint,
    headers=headers,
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

# %%
assert False

# %% [markdown]
# ### Query without bounding box
#
# Let's try making a query without a bounding box.

# %%
query = {"id": None,
         "swath" : "IW1",
         "burstCycle" : "0840",
         "direction" : "descending",
         "releases" : ["2019-2023"],
         "levels" : ["L2B"]
         }
r = requests.post(f"{api_endpoint}/search", headers=headers, data=json.dumps(query))
result = r.json()
print(result["message"]) if "message" in result else None
print(f"Got {len(result['hits'])} hits. First hit:")
result["hits"][0] if len(result["hits"]) > 0 else None


# %%
# Let's run a query for a single L3 dataset
query = {"id": None,
         "tileId" : "E40N30",
         "releases" : ["2019-2023"],
         "levels" : ["L3"],
         "productType" : "ORTHO-UP"
         }
r = requests.post(f"{api_endpoint}/search", headers=headers, data=json.dumps(query))
result = r.json()
result

# %%
links = []
for hit in result["hits"]:
    link = f"{api_endpoint}/download/{hit['filename']}?id={result['id']}"
    links.append(link)
print(links)

# %% [markdown]
# The resulting links can be used to download datasets by calling an external tool such as `curl` or `wget` or by implementing your own download code in your language of choice. Note that if the query ID is idle (i.e, not used to download anything or perform additional queries), the ID will eventually expire and the query must be performed again to obtain a new query ID.
