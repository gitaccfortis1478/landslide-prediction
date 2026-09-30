def get_observation_history_columns(num_prev_observations: int) -> list[str]:
    observation_columns = sum([
        [f"observation_{i}_age_at_cutoff", f"mean_observation_{i}", f"std_observation_{i}"]
        for i in range(1, num_prev_observations + 1)
    ], start=[])
    return observation_columns


def get_target_columns_and_no_landslide_columns(target_class_ranges: dict[str, tuple[int, int]]) -> tuple[list[str], str]:
    
    max_date = max(sum(target_class_ranges.values(), start=()))
    
    no_landslide_column = f"no_landslide_within_next_{max_date}_days"

    target_columns = [
        *target_class_ranges.keys(),
        no_landslide_column
    ]
    
    return (target_columns, no_landslide_column)
    
    
    

