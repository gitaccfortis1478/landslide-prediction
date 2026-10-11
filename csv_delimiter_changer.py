import sys
import csv
from pathlib import Path
import current_data_details

IN_DELIMITER = "|"
OUT_DELIMITER = ","

csv.field_size_limit(sys.maxsize)

def main():
    IN_DATA_DIR = current_data_details.PROJECT_ROOT / "data" / "downloaded_data"
    OUT_DATA_DIR = current_data_details.PROJECT_ROOT / "data" / "delimiter_fixed_data"

    # Find all CSV files, including those in subfolders
    csv_files = list(IN_DATA_DIR.rglob("*.csv"))

    print(f"Found {len(csv_files)} CSV files.")

    for input_file in csv_files:
        # Get the path relative to downloaded_data/
        relative_path = input_file.relative_to(IN_DATA_DIR)

        # Create the corresponding output path
        output_file = OUT_DATA_DIR / relative_path

        # Create the parent directory if it doesn't exist
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Read with | delimiter and write with , delimiter
        with (
            input_file.open("r", newline="", encoding="utf-8") as infile,
            output_file.open("w", newline="", encoding="utf-8") as outfile,
        ):
            reader = csv.reader(infile, delimiter=IN_DELIMITER)
            writer = csv.writer(outfile, delimiter=OUT_DELIMITER)

            for row in reader:
                writer.writerow(row)

        print(f"Converted: {input_file} -> {output_file}")

    print("\nConversion complete!")


if __name__ == "__main__":
    main()
