from pathlib import Path
from zipfile import ZipFile
from openpyxl import load_workbook
import shutil

zip_path = Path(r"C:\Users\RIYAS MN\Downloads\online+retail+ii.zip")
output_dir = Path(r"C:\Project\RetailML\data\raw")
output_path = output_dir / "online_retail_II.xlsx"

output_dir.mkdir(parents=True, exist_ok=True)

print("Checking ZIP archive...")

with ZipFile(zip_path, "r") as archive:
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

    if not output_path.exists():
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
