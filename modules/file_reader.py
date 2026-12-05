from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import openpyxl
import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def get_file_extension(filename: str) -> str:
    """Return the lowercase file extension including the leading dot."""
    return Path(filename).suffix.lower()


def list_sheet_names(source: Union[str, Path, object], filename: Optional[str] = None) -> List[str]:
    """
    Return sheet names for Excel files, or ['CSV_Data'] for CSV files.
    `source` can be a file path (str/Path) or a file-like object (e.g., Streamlit UploadedFile).
    """
    resolved_name = filename
    if resolved_name is None and isinstance(source, (str, Path)):
        resolved_name = Path(source).name
    if resolved_name is None and hasattr(source, "name"):
        resolved_name = Path(source.name).name

    ext = get_file_extension(resolved_name or "")
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext or 'unknown'}'. Supported types: .csv, .xlsx, .xls")

    if ext == ".csv":
        return ["CSV_Data"]

    if ext == ".xlsx":
        if hasattr(source, "seek"):
            source.seek(0)
        wb = openpyxl.load_workbook(source, read_only=True, data_only=True)
        try:
            return list(wb.sheetnames)
        finally:
            wb.close()

    # .xls fallback via pandas/xlrd if installed
    if hasattr(source, "seek"):
        source.seek(0)
    excel_file = pd.ExcelFile(source)
    return list(excel_file.sheet_names)


def read_sheet_with_refs(
    source: Union[str, Path, object],
    sheet_name: Optional[str] = None,
    filename: Optional[str] = None,
    header_row_1based: int = 1,
) -> Tuple[pd.DataFrame, List[str], List[int]]:
    """
    Read a CSV or Excel sheet and return:
    - df: DataFrame with stripped column headers
    - raw_headers: list of raw column names
    - source_rows: 1-based row numbers in the original file corresponding to each DataFrame row
    """
    if header_row_1based < 1:
        raise ValueError("header_row_1based must be 1 or greater.")

    resolved_name = filename
    if resolved_name is None and isinstance(source, (str, Path)):
        resolved_name = Path(source).name
    if resolved_name is None and hasattr(source, "name"):
        resolved_name = Path(source.name).name

    ext = get_file_extension(resolved_name or "")
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext or 'unknown'}'. Supported types: .csv, .xlsx, .xls")

    if hasattr(source, "seek"):
        source.seek(0)

    header_idx_0based = header_row_1based - 1

    if ext == ".csv":
        df = pd.read_csv(source, header=header_idx_0based)
        # In a CSV, header is at line `header_row_1based`; data starts on the next line.
        # Note: blank/skipped lines in pandas aren't individually tracked without line-by-line parsing,
        # so we compute sequential 1-based line numbers starting after the header row.
        source_rows = [header_row_1based + 1 + i for i in range(len(df))]
    elif ext == ".xlsx":
        wb = openpyxl.load_workbook(source, read_only=True, data_only=True)
        try:
            target_sheet = sheet_name or wb.sheetnames[0]
            if target_sheet not in wb.sheetnames:
                raise ValueError(f"Sheet '{target_sheet}' not found. Available sheets: {wb.sheetnames}")
            ws = wb[target_sheet]
            rows_iter = ws.iter_rows(values_only=True)

            header_vals = None
            actual_header_row = None
            for idx, row_vals in enumerate(rows_iter, start=1):
                if idx == header_row_1based:
                    header_vals = list(row_vals)
                    actual_header_row = idx
                    break

            if header_vals is None:
                return pd.DataFrame(), [], []

            raw_headers = [
                f"Unnamed_Col_{col_idx}" if val is None or str(val).strip() == "" else str(val).strip()
                for col_idx, val in enumerate(header_vals, start=1)
            ]

            data_rows: List[List[object]] = []
            source_rows = []
            current_row_num = actual_header_row
            for row_vals in rows_iter:
                current_row_num += 1
                row_list = list(row_vals)
                # Pad or trim row to match header length
                if len(row_list) < len(raw_headers):
                    row_list.extend([None] * (len(raw_headers) - len(row_list)))
                elif len(row_list) > len(raw_headers):
                    row_list = row_list[: len(raw_headers)]
                data_rows.append(row_list)
                source_rows.append(current_row_num)

            df = pd.DataFrame(data_rows, columns=raw_headers)
        finally:
            wb.close()
    else:
        # .xls via pandas
        target_sheet = sheet_name if sheet_name else 0
        df = pd.read_excel(source, sheet_name=target_sheet, header=header_idx_0based)
        source_rows = [header_row_1based + 1 + i for i in range(len(df))]

    df.columns = [str(col).strip() for col in df.columns]
    raw_headers = list(df.columns)
    return df, raw_headers, source_rows


def get_sample_values(df: pd.DataFrame, max_samples: int = 3) -> Dict[str, List[str]]:
    """Return up to `max_samples` non-null sample values per column as readable strings."""
    samples: Dict[str, List[str]] = {}
    for col in df.columns:
        non_null = df[col].dropna()
        vals: List[str] = []
        for item in non_null.head(max_samples):
            s = str(item).strip()
            if s != "":
                vals.append(s)
        samples[col] = vals
    return samples