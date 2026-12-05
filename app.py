from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import streamlit as st

from modules.file_reader import (
    get_sample_values,
    list_sheet_names,
    read_sheet_with_refs,
)
from modules.column_mapper import (
    STANDARD_FIELDS,
    apply_confirmed_mapping,
    suggest_column_mappings,
)
from modules.data_validator import validate_mapped_data
from modules.data_processor import analyze_extra_columns, standardize_and_enrich
from modules.quality_analysis import filter_records
from modules.recommendations import AnalysisBundle, build_analysis_and_recommendations


st.set_page_config(
    page_title="QualiSense — Intelligent QC Assistant",
    layout="wide",
)

st.caption("QualiSense")
st.title("Intelligent QC Assistant")
st.caption(
    "Decision-support prototype for medical-device manufacturing quality inspection. "
    "All findings are statistical observations requiring human QC engineer verification before disposition or CAPA decisions."
)

for folder_name in ["uploads", "processed", "reports", "sample_data"]:
    Path(folder_name).mkdir(parents=True, exist_ok=True)


def _format_int_metric(val: Optional[float]) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{int(round(float(val))):,}"


def _format_pct_metric(val: Optional[float]) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):.2f}%"


def build_edited_original_excel(edited_df: pd.DataFrame, sheet_name: str) -> bytes:
    """Export the edited original worksheet as an Excel file without modifying the uploaded file."""
    output = BytesIO()
    safe_sheet = (sheet_name or "Sheet1")[:31]
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        edited_df.to_excel(writer, sheet_name=safe_sheet, index=False)
    return output.getvalue()


def build_excel_export(
    std_df: pd.DataFrame,
    bundle: AnalysisBundle,
    extra_analysis: Dict[str, dict],
) -> bytes:
    """Create a multi-sheet Excel export containing standardized data, summaries, and extra-column profiles."""
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        std_df.to_excel(writer, sheet_name="Standardized_Data", index=False)

        kpi_df = pd.DataFrame([bundle.kpis])
        kpi_df.to_excel(writer, sheet_name="Overall_KPIs", index=False)

        if not bundle.by_machine.empty:
            bundle.by_machine.to_excel(writer, sheet_name="By_Machine", index=False)
        if not bundle.by_supplier.empty:
            bundle.by_supplier.to_excel(writer, sheet_name="By_Supplier", index=False)
        if not bundle.by_product.empty:
            bundle.by_product.to_excel(writer, sheet_name="By_Product", index=False)
        if not bundle.by_batch.empty:
            bundle.by_batch.to_excel(writer, sheet_name="By_Batch", index=False)
        if not bundle.defect_summary.empty:
            bundle.defect_summary.to_excel(writer, sheet_name="Defect_Frequency", index=False)

        if bundle.prioritized_items:
            inv_rows = [
                {
                    "Rank": item.rank,
                    "Priority": item.priority,
                    "Area": item.area,
                    "Observation": item.observation,
                    "Evidence": item.evidence,
                    "Sample_Size": item.sample_size,
                    "Source_Refs": item.source_refs,
                    "Suggested_QC_Action": item.suggested_qc_action,
                    "Caveat": item.caveat,
                }
                for item in bundle.prioritized_items
            ]
            pd.DataFrame(inv_rows).to_excel(writer, sheet_name="Investigation_List", index=False)

        if extra_analysis:
            extra_rows = []
            for col_name, info in extra_analysis.items():
                row_entry = {
                    "Extra_Column": col_name,
                    "Detected_Type": info.get("data_type"),
                    "Non_Null_Count": info.get("non_null_count"),
                    "Missing_Count": info.get("missing_count"),
                    "Min": info.get("min"),
                    "Mean": info.get("mean"),
                    "Max": info.get("max"),
                    "Std": info.get("std"),
                    "IQR_Outliers": info.get("iqr_outlier_count"),
                    "Unique_Values": info.get("unique_values"),
                    "Distribution_Summary": str(info.get("top_distribution", "")),
                }
                extra_rows.append(row_entry)
            pd.DataFrame(extra_rows).to_excel(writer, sheet_name="Extra_Columns_Profile", index=False)

    return output.getvalue()


def build_markdown_report(
    filename: str,
    sheet_name: str,
    bundle: AnalysisBundle,
    validation_issues: list,
    extra_analysis: Dict[str, dict],
) -> str:
    """Build a draft QC observation report in Markdown format for human review."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    k = bundle.kpis
    rej_str = _format_pct_metric(k.get("rejection_rate_pct"))
    acc_str = _format_pct_metric(k.get("acceptance_rate_pct"))

    lines = [
        "# Draft Quality Control Observation Report",
        "",
        f"- **Generated:** {now_str}",
        f"- **Source File:** `{filename}` (Sheet: `{sheet_name}`)",
        "- **Status:** DRAFT FOR QC ENGINEER REVIEW (Not an automated disposition or root-cause determination)",
        "",
        "## 1. Overall Quality Summary (Filtered View)",
        f"- **Records Analysed:** {k.get('record_count', 0)}",
        f"- **Produced Quantity:** {_format_int_metric(k.get('quantity_produced'))}",
        f"- **Inspected Quantity:** {_format_int_metric(k.get('quantity_inspected'))}",
        f"- **Accepted Quantity:** {_format_int_metric(k.get('quantity_accepted'))}",
        f"- **Defective Quantity:** {_format_int_metric(k.get('quantity_defective'))}",
        f"- **Sample Rejection Rate (% of Inspected):** {rej_str}",
        f"- **Sample Acceptance Rate (% of Inspected):** {acc_str}",
        "",
        "## 2. Prioritised Areas for QC Investigation",
    ]

    if not bundle.prioritized_items:
        lines.append("- No elevated pattern flags triggered under current filter thresholds.")
    else:
        for item in bundle.prioritized_items:
            lines.extend(
                [
                    f"### #{item.rank} [{item.priority}] {item.area}",
                    f"- **Observation:** {item.observation}",
                    f"- **Evidence:** {item.evidence}",
                    f"- **Sample Size:** {item.sample_size}",
                    f"- **Source References:** {item.source_refs or 'N/A'}",
                    f"- **Suggested QC Verification:** {item.suggested_qc_action}",
                    f"- **Caveat:** {item.caveat}",
                    "",
                ]
            )

    lines.append("## 3. Data Validation & Quality Checks")
    if not validation_issues:
        lines.append("- No validation warnings or errors detected.")
    else:
        for iss in validation_issues:
            rows_txt = ", ".join(str(r) for r in iss.source_rows[:15])
            lines.append(f"- **[{iss.severity.upper()}] ({iss.category}):** {iss.message} (Rows: {rows_txt})")

    lines.append("")
    lines.append("## 4. Unmapped / Extra Columns Profiled")
    if not extra_analysis:
        lines.append("- No unmapped extra columns were present.")
    else:
        for col_name, info in extra_analysis.items():
            if info.get("data_type") == "numeric":
                lines.append(
                    f"- **`{col_name}` (Numeric):** count={info.get('numeric_count')}, "
                    f"min={info.get('min')}, mean={info.get('mean')}, max={info.get('max')}, "
                    f"IQR outliers={info.get('iqr_outlier_count')}"
                )
            elif info.get("data_type") == "categorical":
                lines.append(
                    f"- **`{col_name}` (Categorical):** non-null={info.get('non_null_count')}, "
                    f"unique={info.get('unique_values')}, top values={info.get('top_distribution')}"
                )
            else:
                lines.append(f"- **`{col_name}`:** Empty / no non-null values.")

    lines.extend(
        [
            "",
            "## 5. Human Review & Sign-Off",
            "- [ ] Source records verified against original worksheet",
            "- [ ] Root-cause investigation completed by qualified QC engineer",
            "- [ ] Containment / CAPA decision documented separately",
        ]
    )
    return "\n".join(lines)


# --- STEP 1: FILE UPLOAD & WORKBOOK INSPECTION ---
st.header("1. Upload & Inspect Quality Datasheet")
uploaded_file = st.file_uploader(
    "Upload an Excel (.xlsx / .xls) or CSV (.csv) quality report",
    type=["xlsx", "xls", "csv"],
)

if uploaded_file is None:
    st.info("Upload a spreadsheet to begin. The original file on disk is never overwritten.")
    st.stop()

file_bytes = uploaded_file.getvalue()
file_buffer = BytesIO(file_bytes)

try:
    sheet_names = list_sheet_names(file_buffer, filename=uploaded_file.name)
except Exception as exc:
    st.error(f"Could not inspect file: {exc}")
    st.stop()

col_s1, col_s2 = st.columns([2, 1])
with col_s1:
    selected_sheet = st.selectbox("Select Worksheet", options=sheet_names, index=0)
with col_s2:
    header_row = int(
        st.number_input("Header Row (1-based)", min_value=1, max_value=50, value=1, step=1)
    )

try:
    raw_df, raw_headers, source_rows = read_sheet_with_refs(
        BytesIO(file_bytes),
        sheet_name=selected_sheet,
        filename=uploaded_file.name,
        header_row_1based=header_row,
    )
except Exception as exc:
    st.error(f"Error reading worksheet '{selected_sheet}': {exc}")
    st.stop()

if raw_df.empty or not raw_headers:
    st.warning("No data rows or headers were found at the selected header row.")
    st.stop()

# --- OPTIONAL INLINE EDITOR FOR ORIGINAL SHEET ---
with st.expander("Edit Original Sheet Data (Optional)", expanded=False):
    st.caption(
        "Double-click any cell to edit values, or add/delete rows below. "
        "All validation, charts, and exports automatically recalculate from your edited table."
    )
    edited_raw_df = st.data_editor(
        raw_df,
        num_rows="dynamic",
        use_container_width=True,
        key=f"raw_editor_{uploaded_file.name}_{selected_sheet}_{header_row}",
    )

    edited_xlsx_bytes = build_edited_original_excel(edited_raw_df, selected_sheet)
    st.download_button(
        label="Download Edited Original Sheet (.xlsx)",
        data=edited_xlsx_bytes,
        file_name=f"{Path(uploaded_file.name).stem}_edited.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

# Sync raw_df and source_rows if rows were edited, added, or deleted
raw_df = edited_raw_df.reset_index(drop=True)
if len(raw_df) != len(source_rows):
    start_row = header_row + 1
    source_rows = list(range(start_row, start_row + len(raw_df)))

if raw_df.empty:
    st.warning("All rows were removed in the editor. Add at least one row to continue.")
    st.stop()

st.write(
    f"**File:** `{uploaded_file.name}` | **Sheet:** `{selected_sheet}` | "
    f"**Rows:** {len(raw_df)} | **Columns:** {len(raw_headers)}"
)
with st.expander(f"Preview Active Working Sheet (All {len(raw_df)} Rows)", expanded=True):
    st.dataframe(raw_df, use_container_width=True)

# --- STEP 2: COLUMN RECOGNITION & USER CONFIRMATION ---
st.header("2. Column Recognition & Confirmation")
mapping_result = suggest_column_mappings(raw_headers)
samples_map = get_sample_values(raw_df, max_samples=3)

if mapping_result.ambiguous_columns:
    st.warning(
        f"{len(mapping_result.ambiguous_columns)} column(s) had uncertain or duplicate matches. "
        "Please review and confirm all mappings below before running analysis."
    )
else:
    st.success("All recognized columns matched with high confidence. Review or adjust any column below.")

field_options = ["(Unmapped - Preserve as Extra Column)"] + list(STANDARD_FIELDS.keys())


def _format_field_option(opt: str) -> str:
    if opt in STANDARD_FIELDS:
        return f"{opt} — {STANDARD_FIELDS[opt]}"
    return opt


user_selected_mapping: Dict[str, Optional[str]] = {}

for suggestion in mapping_result.suggestions:
    src_col = suggestion.source_column
    sample_preview = ", ".join(samples_map.get(src_col, [])) or "(no non-null samples)"
    default_target = (
        suggestion.suggested_field
        if suggestion.suggested_field in STANDARD_FIELDS
        else "(Unmapped - Preserve as Extra Column)"
    )
    default_idx = field_options.index(default_target)

    c1, c2, c3 = st.columns([2.2, 2.3, 2.5])
    with c1:
        badge = (
            "Needs Confirmation"
            if suggestion.needs_confirmation
            else ("Matched" if suggestion.suggested_field else "Extra / Unmapped")
        )
        st.markdown(f"**`{src_col}`** (`{badge}`)")
        st.caption(f"Samples: {sample_preview}")
    with c2:
        chosen = st.selectbox(
            f"Map '{src_col}' to:",
            options=field_options,
            index=default_idx,
            format_func=_format_field_option,
            key=f"map_{uploaded_file.name}_{selected_sheet}_{header_row}_{src_col}",
            label_visibility="collapsed",
        )
    with c3:
        st.caption(suggestion.reason)

    user_selected_mapping[src_col] = None if chosen.startswith("(Unmapped") else chosen

active_rename_map, unmapped_cols, duplicate_targets = apply_confirmed_mapping(user_selected_mapping)

if duplicate_targets:
    st.error(
        f"Multiple source columns are mapped to the same standard field: {duplicate_targets}. "
        "Please assign each standard field to at most one column."
    )
    st.stop()

drop_dups = st.checkbox("Remove exact duplicate rows during validation", value=False)

# --- STEP 3: VALIDATE & STANDARDIZE ---
mapped_df = raw_df.rename(columns=active_rename_map)
val_report = validate_mapped_data(
    mapped_df=mapped_df,
    source_sheet=selected_sheet,
    source_rows=source_rows,
    drop_duplicates=drop_dups,
)
std_df, extra_cols = standardize_and_enrich(
    validated_df=val_report.cleaned_df,
    source_file=uploaded_file.name,
    unmapped_columns=unmapped_cols,
)

st.header("3. Data Validation & Standardised Table")
v1, v2, v3 = st.columns(3)
v1.metric("Validation Warnings", val_report.warning_count)
v2.metric("Validation Errors", val_report.error_count)
v3.metric("Unmapped Extra Columns Preserved", len(extra_cols))

if val_report.issues:
    with st.expander("View Validation Issues & Source Row References", expanded=True):
        for iss in val_report.issues:
            rows_str = ", ".join(str(r) for r in iss.source_rows[:20])
            if iss.severity == "error":
                st.error(f"[{iss.category}] {iss.message} — Sheet `{iss.source_sheet}`, Rows: {rows_str}")
            else:
                st.warning(f"[{iss.category}] {iss.message} — Sheet `{iss.source_sheet}`, Rows: {rows_str}")
else:
    st.info("No data validation issues detected.")

with st.expander("View Standardised Internal Data Table", expanded=False):
    st.dataframe(std_df, use_container_width=True)

# --- STEP 4: SEGREGATE & FILTER ---
st.header("4. Segregate & Filter Records")
f_cols = st.columns(3)


def _unique_vals(df: pd.DataFrame, col: str) -> List[str]:
    if col not in df.columns:
        return []
    vals = df[col].dropna().astype(str).str.strip()
    return sorted([v for v in vals.unique() if v != ""])


with f_cols[0]:
    sel_machines = st.multiselect("Machine / Equipment", _unique_vals(std_df, "machine_id"))
    sel_suppliers = st.multiselect("Supplier / Vendor", _unique_vals(std_df, "supplier"))
with f_cols[1]:
    sel_products = st.multiselect("Product / Model", _unique_vals(std_df, "product"))
    sel_batches = st.multiselect("Batch / Lot", _unique_vals(std_df, "batch_id"))
with f_cols[2]:
    sel_defects = st.multiselect("Defect Type", _unique_vals(std_df, "defect_type"))
    sel_categories = st.multiselect("Defect Category", _unique_vals(std_df, "defect_category"))

filtered_df = filter_records(
    std_df,
    machines=sel_machines,
    suppliers=sel_suppliers,
    products=sel_products,
    batches=sel_batches,
    defect_types=sel_defects,
    defect_categories=sel_categories,
)

if filtered_df.empty:
    st.warning("No records match the current filter selection.")
    st.stop()

# --- STEP 5: QUALITY ANALYSIS, CHARTS & EXTRA-COLUMN INSIGHTS ---
extra_analysis = analyze_extra_columns(filtered_df, extra_cols)
bundle = build_analysis_and_recommendations(filtered_df, extra_column_analysis=extra_analysis)
kpis = bundle.kpis

st.header("5. Quality Performance & Pattern Analysis")
m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Records", kpis.get("record_count", 0))
m2.metric("Produced Qty", _format_int_metric(kpis.get("quantity_produced")))
m3.metric("Inspected Qty", _format_int_metric(kpis.get("quantity_inspected")))
m4.metric("Defective Qty", _format_int_metric(kpis.get("quantity_defective")))
m5.metric(
    "Sample Rejection Rate (%)",
    _format_pct_metric(kpis.get("rejection_rate_pct")),
    help="Calculated as Defective Qty / Inspected Qty when Inspected Qty > 0.",
)
m6.metric(
    "Sample Acceptance Rate (%)",
    _format_pct_metric(kpis.get("acceptance_rate_pct")),
    help="Calculated as Accepted Qty (or Inspected - Defective) / Inspected Qty when Inspected Qty > 0.",
)

tab_m, tab_s, tab_p, tab_d, tab_t, tab_extra = st.tabs(
    ["By Machine", "By Supplier", "By Product", "Defect Frequency", "Date Trend", "Extra / Unmapped Columns"]
)

with tab_m:
    if bundle.by_machine.empty:
        st.info("No `machine_id` column mapped.")
    else:
        st.dataframe(bundle.by_machine, use_container_width=True)
        chart_m = bundle.by_machine.dropna(subset=["rejection_rate_pct"]).set_index("machine_id")
        if not chart_m.empty:
            st.bar_chart(chart_m["rejection_rate_pct"])

with tab_s:
    if bundle.by_supplier.empty:
        st.info("No `supplier` column mapped.")
    else:
        st.dataframe(bundle.by_supplier, use_container_width=True)
        chart_s = bundle.by_supplier.dropna(subset=["rejection_rate_pct"]).set_index("supplier")
        if not chart_s.empty:
            st.bar_chart(chart_s["rejection_rate_pct"])

with tab_p:
    if bundle.by_product.empty:
        st.info("No `product` column mapped.")
    else:
        st.dataframe(bundle.by_product, use_container_width=True)

with tab_d:
    if bundle.defect_summary.empty:
        st.info("No `defect_type` or `defect_category` column mapped.")
    else:
        st.dataframe(bundle.defect_summary, use_container_width=True)
        def_idx = "defect_type" if "defect_type" in bundle.defect_summary.columns else "defect_category"
        chart_d = bundle.defect_summary.set_index(def_idx)
        if not chart_d.empty:
            st.bar_chart(chart_d["occurrence_records"])

with tab_t:
    if bundle.by_date.empty:
        st.info("No `date` column mapped.")
    else:
        st.dataframe(bundle.by_date, use_container_width=True)
        dated = (
            bundle.by_date[bundle.by_date["date"] != "(Missing)"]
            .dropna(subset=["rejection_rate_pct"])
            .sort_values("date")
        )
        if len(dated) >= 2:
            st.line_chart(dated.set_index("date")["rejection_rate_pct"])

with tab_extra:
    if not extra_analysis:
        st.info("All columns were mapped to standard fields—no extra columns to profile.")
    else:
        st.caption("Unrecognized columns from your spreadsheet are preserved and profiled automatically:")
        for raw_name, info in extra_analysis.items():
            st.subheader(f"Extra Column: `{raw_name}` ({info.get('data_type')})")
            st.json(info)

# --- STEP 6: PRIORITISED INVESTIGATION LIST ---
st.header("6. Prioritised Areas for QC Investigation")
if not bundle.prioritized_items:
    st.info("No elevated pattern flags triggered for the current selection.")
else:
    for item in bundle.prioritized_items:
        with st.container():
            st.markdown(f"### #{item.rank} [{item.priority} Priority] — {item.area}")
            st.write(f"**Observation:** {item.observation}")
            st.write(f"**Evidence:** {item.evidence} | **Sample Size:** {item.sample_size}")
            if item.source_refs:
                st.write(f"**Source References:** `{item.source_refs}`")
            st.write(f"**Suggested QC Verification:** {item.suggested_qc_action}")
            st.caption(f"Caveat: {item.caveat}")
            st.divider()

# --- STEP 7: DOWNLOAD OUTPUTS ---
st.header("7. Export Processed Data & Draft QC Report")
excel_bytes = build_excel_export(filtered_df, bundle, extra_analysis)
csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
report_md = build_markdown_report(
    filename=uploaded_file.name,
    sheet_name=selected_sheet,
    bundle=bundle,
    validation_issues=val_report.issues,
    extra_analysis=extra_analysis,
)

base_stem = Path(uploaded_file.name).stem
d1, d2, d3 = st.columns(3)
with d1:
    st.download_button(
        label="Download Processed Workbook (.xlsx)",
        data=excel_bytes,
        file_name=f"{base_stem}_qc_processed.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
with d2:
    st.download_button(
        label="Download Standardised CSV (.csv)",
        data=csv_bytes,
        file_name=f"{base_stem}_qc_standardised.csv",
        mime="text/csv",
    )
with d3:
    st.download_button(
        label="Download Draft QC Report (.md)",
        data=report_md.encode("utf-8"),
        file_name=f"{base_stem}_qc_report.md",
        mime="text/markdown",
    )
