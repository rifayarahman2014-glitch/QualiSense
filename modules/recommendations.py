from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import pandas as pd

from modules.quality_analysis import compute_overall_kpis, summarize_by_group, summarize_defect_frequency


@dataclass
class InvestigationItem:
    rank: int
    priority: str  # "High", "Medium", "Low"
    area: str
    observation: str
    suggested_qc_action: str
    evidence: str
    sample_size: str
    source_refs: str = ""
    caveat: str = ""


@dataclass
class AnalysisBundle:
    kpis: Dict[str, Any]
    by_machine: pd.DataFrame
    by_supplier: pd.DataFrame
    by_product: pd.DataFrame
    by_batch: pd.DataFrame
    by_date: pd.DataFrame
    defect_summary: pd.DataFrame
    prioritized_items: List[InvestigationItem] = field(default_factory=list)


def _format_source_refs(df: pd.DataFrame, max_items: int = 8) -> str:
    refs: List[str] = []
    if "_source_sheet" in df.columns and "_source_row" in df.columns:
        for _, r in df.head(max_items).iterrows():
            refs.append(f"{r['_source_sheet']}!R{r['_source_row']}")
    elif "_source_row" in df.columns:
        for r_val in df["_source_row"].dropna().head(max_items):
            refs.append(f"Row {int(r_val)}")
    return ", ".join(refs)


def build_analysis_and_recommendations(
    df: pd.DataFrame,
    extra_column_analysis: Optional[Dict[str, Dict[str, Any]]] = None,
) -> AnalysisBundle:
    """
    Compute grouped quality summaries, rule-based pattern flags, and a prioritized list
    of areas for QC investigation with evidence, sample sizes, and caveats.
    """
    kpis = compute_overall_kpis(df)
    by_machine = summarize_by_group(df, "machine_id")
    by_supplier = summarize_by_group(df, "supplier")
    by_product = summarize_by_group(df, "product")
    by_batch = summarize_by_group(df, "batch_id")
    by_date = summarize_by_group(df, "date")
    defect_summary = summarize_defect_frequency(df)

    items: List[InvestigationItem] = []
    overall_rej = kpis.get("rejection_rate_pct")

    # 1. High-rejection groups across key dimensions (machine_id, supplier, product, batch_id)
    group_configs = [
        ("machine_id", "Machine / Equipment", by_machine),
        ("supplier", "Supplier / Vendor", by_supplier),
        ("product", "Product / Model", by_product),
        ("batch_id", "Batch / Lot", by_batch),
    ]

    for col_name, label, grp_df in group_configs:
        if grp_df.empty or "rejection_rate_pct" not in grp_df.columns:
            continue
        valid_rates = grp_df.dropna(subset=["rejection_rate_pct"])
        if valid_rates.empty:
            continue

        top_row = valid_rates.iloc[0]
        top_val = str(top_row[col_name])
        top_rate = float(top_row["rejection_rate_pct"])
        top_recs = int(top_row["records"])
        top_prod = top_row.get("quantity_produced")
        top_def = top_row.get("quantity_defective")
        caveat = str(top_row.get("data_caveat") or "")

        # Flag if top group has elevated rejection rate (either >= 5% or >= 1.5x overall rejection rate)
        elevated = top_rate >= 5.0 or (
            overall_rej is not None and overall_rej > 0 and top_rate >= 1.5 * overall_rej
        )

        if elevated and len(valid_rates) >= 1:
            sub_df = df[df[col_name].astype(str) == top_val] if col_name in df.columns else pd.DataFrame()
            src_refs = _format_source_refs(sub_df)
            sample_desc = f"{top_recs} record(s)"
            if top_prod is not None and pd.notna(top_prod):
                sample_desc += f", {int(float(top_prod)):,} produced units"

            def_str = f"{int(float(top_def)):,}" if (top_def is not None and pd.notna(top_def)) else "N/A"
            prod_str = f"{int(float(top_prod)):,}" if (top_prod is not None and pd.notna(top_prod)) else "N/A"
            overall_str = f"{overall_rej:.2f}%" if overall_rej is not None else "N/A"

            priority = "High" if (top_rate >= 8.0 or (overall_rej is not None and top_rate >= 2.0 * overall_rej)) else "Medium"

            items.append(
                InvestigationItem(
                    rank=0,
                    priority=priority,
                    area=f"{label}: {top_val}",
                    observation=(
                        f"{label} '{top_val}' shows the highest observed rejection rate ({top_rate:.2f}%) "
                        f"in this dataset (overall observed rate: {overall_str})."
                    ),
                    suggested_qc_action=(
                        f"Review recent records, batches, defect breakdown, and operating/inspection conditions for "
                        f"{label.lower()} '{top_val}' before drawing root-cause conclusions."
                    ),
                    evidence=f"Defective qty: {def_str} out of {prod_str} produced ({top_rate:.2f}%).",
                    sample_size=sample_desc,
                    source_refs=src_refs,
                    caveat=caveat or "Observed correlation in uploaded data; verify product mix, batch size, and inspection records.",
                )
            )

    # 2. Repeated / dominant defect types or categories
    if not defect_summary.empty:
        def_col = "defect_type" if "defect_type" in defect_summary.columns else "defect_category"
        top_def_row = defect_summary.iloc[0]
        def_name = str(top_def_row[def_col])
        def_occ = int(top_def_row["occurrence_records"])
        def_share = float(top_def_row["record_share_pct"])
        def_qty = top_def_row.get("total_defective_qty")

        if def_occ >= 2 or def_share >= 40.0:
            sub_def = df[df[def_col].astype(str) == def_name] if def_col in df.columns else pd.DataFrame()
            qty_part = f", {int(float(def_qty)):,} total defective units" if (def_qty is not None and pd.notna(def_qty)) else ""
            items.append(
                InvestigationItem(
                    rank=0,
                    priority="High" if def_share >= 50.0 else "Medium",
                    area=f"Defect Pattern: {def_name}",
                    observation=f"'{def_name}' accounts for {def_share:.1f}% of defect records ({def_occ} occurrence(s){qty_part}).",
                    suggested_qc_action=(
                        f"Inspect records associated with '{def_name}' across machines, batches, and suppliers to check "
                        f"for recurring inspection criteria or process trends."
                    ),
                    evidence=f"{def_occ} of {len(df)} records ({def_share:.1f}%){qty_part}.",
                    sample_size=f"{def_occ} matching record(s) out of {len(df)} total rows",
                    source_refs=_format_source_refs(sub_def),
                    caveat="Counts reflect logged records; confirm whether defect definitions are consistent across sheets/suppliers.",
                )
            )

    # 3. Trend / change over time when multiple dates have rejection rates
    if not by_date.empty and "rejection_rate_pct" in by_date.columns:
        dated = by_date[by_date["date"] != "(Missing)"].dropna(subset=["rejection_rate_pct"]).sort_values("date")
        if len(dated) >= 2:
            first_row = dated.iloc[0]
            last_row = dated.iloc[-1]
            diff_pts = float(last_row["rejection_rate_pct"]) - float(first_row["rejection_rate_pct"])
            if abs(diff_pts) >= 2.0:
                direction = "increased" if diff_pts > 0 else "decreased"
                items.append(
                    InvestigationItem(
                        rank=0,
                        priority="Medium" if diff_pts > 0 else "Low",
                        area=f"Date Trend ({first_row['date']} to {last_row['date']})",
                        observation=(
                            f"Observed rejection rate {direction} by {abs(diff_pts):.2f} percentage points "
                            f"from {first_row['date']} ({float(first_row['rejection_rate_pct']):.2f}%) to "
                            f"{last_row['date']} ({float(last_row['rejection_rate_pct']):.2f}%)."
                        ),
                        suggested_qc_action=(
                            "Check whether batch mix, inspection timing, supplier lots, or process parameters changed between these dates."
                        ),
                        evidence=f"{first_row['date']}: {float(first_row['rejection_rate_pct']):.2f}% -> {last_row['date']}: {float(last_row['rejection_rate_pct']):.2f}%.",
                        sample_size=f"{len(dated)} dated group(s) across {len(df)} record(s)",
                        source_refs=_format_source_refs(df),
                        caveat="Compare only if daily volumes and reporting completeness are comparable.",
                    )
                )

    # 4. Observations from extra / unmapped columns (outliers or elevated category rejection rates)
    if extra_column_analysis:
        for raw_col, info in extra_column_analysis.items():
            dtype = info.get("data_type")
            if dtype == "numeric" and info.get("iqr_outlier_count", 0) > 0:
                out_rows = info.get("iqr_outlier_rows", [])
                items.append(
                    InvestigationItem(
                        rank=0,
                        priority="Low",
                        area=f"Unmapped Numeric Column: {raw_col}",
                        observation=(
                            f"Non-standard column '{raw_col}' has {info['iqr_outlier_count']} IQR outlier value(s) "
                            f"(range: {info['min']} to {info['max']}, mean: {info['mean']})."
                        ),
                        suggested_qc_action=(
                            f"Verify whether outlier readings in '{raw_col}' correspond to high-defect rows or measurement/unit differences."
                        ),
                        evidence=f"Mean={info['mean']}, Min={info['min']}, Max={info['max']}, Outliers={info['iqr_outlier_count']}.",
                        sample_size=f"{info.get('numeric_count', info['non_null_count'])} numeric value(s)",
                        source_refs=", ".join(f"Row {r}" for r in out_rows[:8]),
                        caveat="Unmapped column analyzed statistically without assuming domain meaning.",
                    )
                )
            elif dtype == "categorical" and "mean_rejection_rate_pct_by_value" in info:
                rates = {k: v for k, v in info["mean_rejection_rate_pct_by_value"].items() if v is not None}
                if rates:
                    top_cat, top_cat_rate = max(rates.items(), key=lambda kv: kv[1])
                    if overall_rej is not None and top_cat_rate >= max(5.0, 1.5 * overall_rej):
                        dist_cnt = info.get("top_distribution", {}).get(top_cat, {}).get("count", 0)
                        items.append(
                            InvestigationItem(
                                rank=0,
                                priority="Low",
                                area=f"Unmapped Category: {raw_col} = {top_cat}",
                                observation=(
                                    f"In unmapped column '{raw_col}', value '{top_cat}' is associated with an average "
                                    f"rejection rate of {top_cat_rate:.2f}%."
                                ),
                                suggested_qc_action=(
                                    f"Check records where '{raw_col}' equals '{top_cat}' to see if this attribute warrants standard tracking."
                                ),
                                evidence=f"Mean rejection rate for '{top_cat}': {top_cat_rate:.2f}% (overall: {overall_rej:.2f}%).",
                                sample_size=f"{dist_cnt} record(s) with '{top_cat}'",
                                source_refs="",
                                caveat="Unmapped column; confirm data consistency before taking action.",
                            )
                        )

    # Sort items: High -> Medium -> Low
    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    items.sort(key=lambda x: priority_order.get(x.priority, 9))
    for idx, item in enumerate(items, start=1):
        item.rank = idx

    return AnalysisBundle(
        kpis=kpis,
        by_machine=by_machine,
        by_supplier=by_supplier,
        by_product=by_product,
        by_batch=by_batch,
        by_date=by_date,
        defect_summary=defect_summary,
        prioritized_items=items,
    )