import argparse
from pathlib import Path
from zipfile import ZipFile
from openpyxl import load_workbook
import shutil

from retailml_config import RAW_DATA_DIR


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract and inspect the UCI Online Retail II Excel workbook."
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=None,
        help="Path to online+retail+ii.zip (required if workbook is not already extracted).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Directory for online_retail_II.xlsx (defaults to retailml_config.RAW_DATA_DIR).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = args.output_dir
    output_path = output_dir / "online_retail_II.xlsx"

    output_dir.mkdir(parents=True, exist_ok=True)

    if not output_path.exists():
        if args.zip_path is None:
            raise FileNotFoundError(
                f"Workbook not found at {output_path}. Provide --zip-path to extract it."
            )
        if not args.zip_path.exists():
            raise FileNotFoundError(f"ZIP archive not found: {args.zip_path}")

        print("Checking ZIP archive...")
        with ZipFile(args.zip_path, "r") as archive:
            bad_file = archive.testzip()
            if bad_file:
                raise RuntimeError(f"Corrupt ZIP member: {bad_file}")

            excel_files = [
                name for name in archive.namelist()
                if name.lower().endswith(".xlsx")
            ]

            if not excel_files:
                raise FileNotFoundError("No Excel workbook found inside ZIP.")

            selected = excel_files[0]
            print(f"Excel workbook found: {selected}")

            with archive.open(selected) as source:
                with output_path.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
            print("Workbook extracted into RetailML.")
    else:
        print("Workbook already exists. Skipping extraction.")

    print(f"\nWorkbook size: {output_path.stat().st_size / (1024**2):.2f} MB")
    print("\nInspecting worksheets...")

    workbook = load_workbook(output_path, read_only=True, data_only=True)

    for sheet in workbook.worksheets:
        print(f"\nWorksheet: {sheet.title}")
        print(f"Rows including header: {sheet.max_row}")
        print(f"Columns: {sheet.max_column}")
        print("Headers:", next(
            sheet.iter_rows(min_row=1, max_row=1, values_only=True)
        ))

    workbook.close()

    print("\nRETAILML DATASET READY!")


if __name__ == "__main__":
    main()
