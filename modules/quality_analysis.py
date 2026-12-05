from typing import Any, Dict, List, Optional
import pandas as pd


def filter_records(
    df: pd.DataFrame,
    machines: Optional[List[str]] = None,
    suppliers: Optional[List[str]] = None,
    products: Optional[List[str]] = None,
    batches: Optional[List[str]] = None,
    defect_types: Optional[List[str]] = None,
    defect_categories: Optional[List[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Filter standardized QC records without mutating the input DataFrame."""
    out = df.copy()

    def _apply_multi(col: str, values: Optional[List[str]]) -> None:
        nonlocal out
        if values and col in out.columns:
            out = out[out[col].astype(str).isin([str(v) for v in values])]

    _apply_multi("machine_id", machines)
    _apply_multi("supplier", suppliers)
    _apply_multi("product", products)
    _apply_multi("batch_id", batches)
    _apply_multi("defect_type", defect_types)
    _apply_multi("defect_category", defect_categories)

    if "date" in out.columns and (start_date or end_date):
        date_series = pd.to_datetime(out["date"], errors="coerce")
        if start_date:
            s_dt = pd.to_datetime(start_date, errors="coerce")
            if pd.notna(s_dt):
                out = out[date_series >= s_dt]
                date_series = pd.to_datetime(out["date"], errors="coerce")
        if end_date:
            e_dt = pd.to_datetime(end_date, errors="coerce")
            if pd.notna(e_dt):
                out = out[date_series <= e_dt]

    return out.reset_index(drop=True)


def _sum_if_present(df: pd.DataFrame, col: str) -> Optional[float]:
    if col not in df.columns:
        return None
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(s) == 0:
        return None
    return float(s.sum())


def compute_overall_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Calculate overall quality summary metrics:
    - Rejection rate (%) = (defective / produced) * 100 when produced > 0 and defective is available
    - Acceptance rate (%) = (accepted / inspected) * 100 when inspected > 0 and accepted is available
    """
    total_records = int(len(df))
    produced = _sum_if_present(df, "quantity_produced")
    inspected = _sum_if_present(df, "quantity_inspected")
    accepted = _sum_if_present(df, "quantity_accepted")
    defective = _sum_if_present(df, "quantity_defective")

    rejection_rate_pct: Optional[float] = None
    if defective is not None and produced is not None and produced > 0:
        rejection_rate_pct = round((defective / produced) * 100.0, 2)

    acceptance_rate_pct: Optional[float] = None
    if accepted is not None and inspected is not None and inspected > 0:
        acceptance_rate_pct = round((accepted / inspected) * 100.0, 2)

    return {
        "record_count": total_records,
        "quantity_produced": produced,
        "quantity_inspected": inspected,
        "quantity_accepted": accepted,
        "quantity_defective": defective,
        "rejection_rate_pct": rejection_rate_pct,
        "acceptance_rate_pct": acceptance_rate_pct,
    }


def summarize_by_group(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """
    Aggregate quantities, rejection rate (%), acceptance rate (%), record count,
    and source row/sheet references by a grouping column (e.g., machine_id, supplier, product, batch_id, date).
    """
    if group_col not in df.columns or df.empty:
        return pd.DataFrame()

    work = df.copy()
    work[group_col] = work[group_col].fillna("(Missing)").astype(str)
    work.loc[work[group_col].str.strip() == "", group_col] = "(Missing)"

    rows: List[Dict[str, Any]] = []
    for grp_val, grp_df in work.groupby(group_col, dropna=False):
        prod = _sum_if_present(grp_df, "quantity_produced")
        insp = _sum_if_present(grp_df, "quantity_inspected")
        acc = _sum_if_present(grp_df, "quantity_accepted")
        defn = _sum_if_present(grp_df, "quantity_defective")

        rej_rate = round((defn / prod) * 100.0, 2) if (defn is not None and prod is not None and prod > 0) else None
        acc_rate = round((acc / insp) * 100.0, 2) if (acc is not None and insp is not None and insp > 0) else None

        low_sample_note = ""
        if len(grp_df) < 3:
            low_sample_note = "Low record count (<3)"
        elif prod is not None and prod < 100:
            low_sample_note = "Small produced volume (<100)"

        row_refs = (
            [int(r) for r in grp_df["_source_row"].dropna().tolist()[:10]]
            if "_source_row" in grp_df.columns
            else []
        )

        rows.append(
            {
                group_col: grp_val,
                "records": int(len(grp_df)),
                "quantity_produced": prod,
                "quantity_inspected": insp,
                "quantity_accepted": acc,
                "quantity_defective": defn,
                "rejection_rate_pct": rej_rate,
                "acceptance_rate_pct": acc_rate,
                "data_caveat": low_sample_note,
                "sample_source_rows": ", ".join(str(x) for x in row_refs),
            }
        )

    summary_df = pd.DataFrame(rows)
    if not summary_df.empty and "rejection_rate_pct" in summary_df.columns:
        summary_df = summary_df.sort_values(
            by=["rejection_rate_pct", "quantity_defective", "records"],
            ascending=[False, False, False],
            na_position="last",
        ).reset_index(drop=True)
    return summary_df


def summarize_defect_frequency(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize frequencies and defective quantities by defect_type and/or defect_category."""
    col = "defect_type" if "defect_type" in df.columns else ("defect_category" if "defect_category" in df.columns else None)
    if col is None or df.empty:
        return pd.DataFrame()

    work = df.copy()
    work[col] = work[col].fillna("(Unspecified)").astype(str)
    work.loc[work[col].str.strip() == "", col] = "(Unspecified)"

    total_records = len(work)
    records = []
    for val, sub in work.groupby(col, dropna=False):
        def_qty = _sum_if_present(sub, "quantity_defective")
        rows = (
            [int(r) for r in sub["_source_row"].dropna().tolist()[:10]]
            if "_source_row" in sub.columns
            else []
        )
        records.append(
            {
                col: val,
                "occurrence_records": int(len(sub)),
                "record_share_pct": round((len(sub) / total_records) * 100.0, 2),
                "total_defective_qty": def_qty,
                "sample_source_rows": ", ".join(str(x) for x in rows),
            }
        )

    out_df = pd.DataFrame(records)
    return out_df.sort_values(
        by=["total_defective_qty", "occurrence_records"],
        ascending=[False, False],
        na_position="last",
    ).reset_index(drop=True)