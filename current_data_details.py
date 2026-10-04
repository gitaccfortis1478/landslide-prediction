NUMBER_OF_PREVIOUS_OBSERVATIONS_TO_CONSIDER = 10

# TARGET_CLASS_RANGES = {
#     "landslide_in_next_1_to_30_days": (1, 30)
# }

# TARGET_CLASS_RANGES = {
#     "landslide_in_next_1_to_60_days": (1, 60)
# }

TARGET_CLASS_RANGES = {
    "landslide_in_next_1_to_7_days": (1, 7)
}

def get_filename_suffix():
    RANGES = "_".join([f"{range[0]}-{range[1]}" for range in TARGET_CLASS_RANGES.values()])
    return f"_hist_{NUMBER_OF_PREVIOUS_OBSERVATIONS_TO_CONSIDER}_{RANGES}"
    
def get_filename_prefix():
    return "1_to_1_days_"