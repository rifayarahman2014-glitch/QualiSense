from dataclasses import dataclass, field
from typing import Dict, List, Optional
import pandas as pd


QUANTITY_FIELDS = [
    "quantity_produced",
    "quantity_inspected",
    "quantity_accepted",
    "quantity_defective",
]


@dataclass
class ValidationIssue:
    severity: str  # "warning" or "error"
    category: str  # e.g., "missing_value", "duplicate", "invalid_number", "impossible_quantity", "date_format"
    message: str
    source_sheet: str
    source_rows: List[int] = field(default_factory=list)


@dataclass
class ValidationReport:
    cleaned_df: pd.DataFrame
    issues: List[ValidationIssue] = field(default_factory=list)
    duplicate_row_count: int = 0
    invalid_number_count: int = 0
    impossible_quantity_count: int = 0
    unparsed_date_count: int = 0

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")


def _to_numeric_series(series: pd.Series) -> pd.Series:
    """Convert string/numeric series to float64, cleaning common thousand commas while preserving unparseable values as NaN."""
    cleaned_str = series.astype(str).str.strip()
    cleaned_str = cleaned_str.where(
        ~series.isna() & (cleaned_str != "") & (cleaned_str.str.lower() != "nan"),
        other=None,
    )
    cleaned_str = cleaned_str.str.replace(",", "", regex=False)
    return pd.to_numeric(cleaned_str, errors="coerce")


def validate_mapped_data(
    mapped_df: pd.DataFrame,
    source_sheet: str,
    source_rows: Optional[List[int]] = None,
    drop_duplicates: bool = False,
) -> ValidationReport:
    """
    Validate mapped quality-control data without fabricating missing values.
    Preserves `_source_file` / `_source_sheet` / `_source_row` metadata if present or attaches them.
    """
    df = mapped_df.copy()
    issues: List[ValidationIssue] = []

    if source_rows is None or len(source_rows) != len(df):
        row_refs = list(range(2, len(df) + 2))
    else:
        row_refs = list(source_rows)

    if "_source_sheet" not in df.columns:
        df["_source_sheet"] = source_sheet
    if "_source_row" not in df.columns:
        df["_source_row"] = row_refs

    # 1. Check duplicate rows across mapped columns (excluding metadata columns)
    data_cols = [c for c in df.columns if not c.startswith("_")]
    dup_mask = df.duplicated(subset=data_cols, keep="first") if data_cols else pd.Series(False, index=df.index)
    dup_rows = [int(r) for r in df.loc[dup_mask, "_source_row"].tolist()]
    duplicate_row_count = int(dup_mask.sum())
    if duplicate_row_count > 0:
        issues.append(
            ValidationIssue(
                severity="warning",
                category="duplicate",
                message=f"Found {duplicate_row_count} duplicate row(s) matching earlier records.",
                source_sheet=source_sheet,
                source_rows=dup_rows,
            )
        )
        if drop_duplicates:
            df = df.loc[~dup_mask].reset_index(drop=True)

    # 2. Validate numeric / quantity columns without inventing values
    invalid_number_count = 0
    for q_col in QUANTITY_FIELDS:
        if q_col not in df.columns:
            continue
        raw_series = df[q_col]
        non_empty_mask = raw_series.notna() & (raw_series.astype(str).str.strip() != "") & (
            raw_series.astype(str).str.strip().str.lower() != "nan"
        )
        numeric_series = _to_numeric_series(raw_series)
        bad_num_mask = non_empty_mask & numeric_series.isna()
        bad_num_rows = [int(r) for r in df.loc[bad_num_mask, "_source_row"].tolist()]
        if bad_num_rows:
            invalid_number_count += len(bad_num_rows)
            issues.append(
                ValidationIssue(
                    severity="error",
                    category="invalid_number",
                    message=f"Column '{q_col}' has {len(bad_num_rows)} non-numeric value(s); left as NaN.",
                    source_sheet=source_sheet,
                    source_rows=bad_num_rows,
                )
            )

        neg_mask = numeric_series.notna() & (numeric_series < 0)
        neg_rows = [int(r) for r in df.loc[neg_mask, "_source_row"].tolist()]
        if neg_rows:
            invalid_number_count += len(neg_rows)
            issues.append(
                ValidationIssue(
                    severity="error",
                    category="impossible_quantity",
                    message=f"Column '{q_col}' has {len(neg_rows)} negative quantity value(s).",
                    source_sheet=source_sheet,
                    source_rows=neg_rows,
                )
            )

        df[q_col] = numeric_series

    # 3. Check impossible quantity relationships where both values are valid numbers
    impossible_quantity_count = 0
    if "quantity_defective" in df.columns and "quantity_produced" in df.columns:
        both_valid = df["quantity_defective"].notna() & df["quantity_produced"].notna()
        exceeds_prod = both_valid & (df["quantity_defective"] > df["quantity_produced"])
        exceed_rows = [int(r) for r in df.loc[exceeds_prod, "_source_row"].tolist()]
        if exceed_rows:
            impossible_quantity_count += len(exceed_rows)
            issues.append(
                ValidationIssue(
                    severity="error",
                    category="impossible_quantity",
                    message=f"'quantity_defective' exceeds 'quantity_produced' in {len(exceed_rows)} row(s).",
                    source_sheet=source_sheet,
                    source_rows=exceed_rows,
                )
            )

    if "quantity_accepted" in df.columns and "quantity_inspected" in df.columns:
        both_insp = df["quantity_accepted"].notna() & df["quantity_inspected"].notna()
        exceeds_insp = both_insp & (df["quantity_accepted"] > df["quantity_inspected"])
        exceed_insp_rows = [int(r) for r in df.loc[exceeds_insp, "_source_row"].tolist()]
        if exceed_insp_rows:
            impossible_quantity_count += len(exceed_insp_rows)
            issues.append(
                ValidationIssue(
                    severity="error",
                    category="impossible_quantity",
                    message=f"'quantity_accepted' exceeds 'quantity_inspected' in {len(exceed_insp_rows)} row(s).",
                    source_sheet=source_sheet,
                    source_rows=exceed_insp_rows,
                )
            )

    # 4. Validate and standardize dates without guessing ambiguous formats silently
    unparsed_date_count = 0
    if "date" in df.columns:
        raw_dates = df["date"]
        non_empty_dates = raw_dates.notna() & (raw_dates.astype(str).str.strip() != "") & (
            raw_dates.astype(str).str.strip().str.lower() != "nan"
        )
        parsed_dates = pd.to_datetime(raw_dates, errors="coerce")
        unparsed_mask = non_empty_dates & parsed_dates.isna()
        unparsed_rows = [int(r) for r in df.loc[unparsed_mask, "_source_row"].tolist()]
        if unparsed_rows:
            unparsed_date_count = len(unparsed_rows)
            issues.append(
                ValidationIssue(
                    severity="warning",
                    category="date_format",
                    message=f"Column 'date' has {len(unparsed_rows)} unparseable date value(s); preserved raw text in '_raw_date'.",
                    source_sheet=source_sheet,
                    source_rows=unparsed_rows,
                )
            )
            df["_raw_date"] = raw_dates
        df["date"] = parsed_dates.dt.strftime("%Y-%m-%d")
        df.loc[parsed_dates.isna(), "date"] = None

    # 5. Report missing values in key mapped fields (without inventing values)
    key_fields_to_check = [
        c for c in ["machine_id", "supplier", "batch_id", "product", "quantity_produced", "quantity_defective"]
        if c in df.columns
    ]
    for col in key_fields_to_check:
        missing_mask = df[col].isna() | (df[col].astype(str).str.strip() == "")
        missing_rows = [int(r) for r in df.loc[missing_mask, "_source_row"].tolist()]
        if missing_rows:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    category="missing_value",
                    message=f"Field '{col}' is missing/blank in {len(missing_rows)} row(s).",
                    source_sheet=source_sheet,
                    source_rows=missing_rows,
                )
            )

    return ValidationReport(
        cleaned_df=df,
        issues=issues,
        duplicate_row_count=duplicate_row_count,
        invalid_number_count=invalid_number_count,
        impossible_quantity_count=impossible_quantity_count,
        unparsed_date_count=unparsed_date_count,
    )