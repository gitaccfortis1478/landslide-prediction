from typing import Literal
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

LEVEL: Literal["L2A", "L2B", "L3"] = "L2B"

NUMBER_OF_PREVIOUS_OBSERVATIONS_TO_CONSIDER = 8

# TARGET_CLASS_RANGES = {
#     "landslide_in_next_1_to_30_days": (1, 30)
# }

# TARGET_CLASS_RANGES = {
#     "landslide_in_next_1_to_60_days": (1, 60)
# }

TARGET_CLASS_RANGES = {
    "landslide_in_next_1_to_30_days": (1, 30)
}

def get_filename_suffix():
    RANGES = "_".join([f"{range[0]}-{range[1]}" for range in TARGET_CLASS_RANGES.values()])
    return f"_hist_{NUMBER_OF_PREVIOUS_OBSERVATIONS_TO_CONSIDER}_{RANGES}"
    
def get_filename_prefix():
    return "prev_8_"