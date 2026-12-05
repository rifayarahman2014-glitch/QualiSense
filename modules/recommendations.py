from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class PrioritizedItem:
  rank: int
  priority: str
  area: str
  observation: str
  evidence: str
  sample_size: str
  source_refs: str
  suggested_qc_action: str
  caveat: str


@dataclass
class AnalysisBundle:
  kpis: Dict[str, Any] = field(default_factory=dict)
  by_machine: pd.DataFrame = field(default_factory=pd.DataFrame)
  by_supplier: pd.DataFrame = field(default_factory=pd.DataFrame)
  by_product: pd.DataFrame = field(default_factory=pd.DataFrame)
  by_batch: pd.DataFrame = field(default_factory=pd.DataFrame)
  by_date: pd.DataFrame = field(default_factory=pd.DataFrame)
  defect_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
  prioritized_items: List[PrioritizedItem] = field(default_factory=list)


def _safe_num_series(df: pd.DataFrame, col: str) -> pd.Series:
  if col in df.columns:
    return pd.to_numeric(df[col], errors="coerce").fillna(0.0)
  return pd.Series(0.0, index=df.index, dtype="float64")


def compute_rates_from_inspected(
    inspected: float,
    defective: float,
    accepted: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float]]:
  """Calculate rejection_rate_pct and acceptance_rate_pct using inspected quantity as denominator."""
  if inspected is None or pd.isna(inspected) or float(inspected) <= 0.0:
    return None, None

  insp_val = float(inspected)
  def_val = float(defective) if defective is not None and not pd.isna(defective) else 0.0
  rej_pct = (def_val / insp_val) * 100.0

  if accepted is not None and not pd.isna(accepted):
    acc_pct = (float(accepted) / insp_val) * 100.0
  else:
    acc_pct = ((insp_val - def_val) / insp_val) * 100.0

  return round(rej_pct, 2), round(acc_pct, 2)


def compute_overall_kpis(df: pd.DataFrame) -> Dict[str, Any]:
  """Compute summary KPIs for the filtered QC dataset using quantity_inspected for rates."""
  record_count = int(len(df))
  has_produced = "quantity_produced" in df.columns
  has_inspected = "quantity_inspected" in df.columns
  has_accepted = "quantity_accepted" in df.columns
  has_defective = "quantity_defective" in df.columns

  produced_sum = float(_safe_num_series(df, "quantity_produced").sum()) if has_produced else None
  inspected_sum = float(_safe_num_series(df, "quantity_inspected").sum()) if has_inspected else None
  defective_sum = float(_safe_num_series(df, "quantity_defective").sum()) if has_defective else None

  if has_accepted:
    accepted_sum = float(_safe_num_series(df, "quantity_accepted").sum())
  elif inspected_sum is not None and defective_sum is not None:
    accepted_sum = max(inspected_sum - defective_sum, 0.0)
  else:
    accepted_sum = None

  rej_rate, acc_rate = compute_rates_from_inspected(
      inspected=inspected_sum if inspected_sum is not None else 0.0,
      defective=defective_sum if defective_sum is not None else 0.0,
      accepted=accepted_sum,
  )

  return {
      "record_count": record_count,
      "quantity_produced": produced_sum,
      "quantity_inspected": inspected_sum,
      "quantity_accepted": accepted_sum,
      "quantity_defective": defective_sum,
      "rejection_rate_pct": rej_rate,
      "acceptance_rate_pct": acc_rate,
  }


def build_group_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
  """Aggregate quantities and compute rejection/acceptance rates against quantity_inspected."""
  if group_col not in df.columns or df.empty:
    return pd.DataFrame()

  work = df.copy()
  work[group_col] = work[group_col].fillna("(Missing)").astype(str).str.strip()
  work.loc[work[group_col] == "", group_col] = "(Missing)"

  has_produced = "quantity_produced" in df.columns
  has_inspected = "quantity_inspected" in df.columns
  has_accepted = "quantity_accepted" in df.columns
  has_defective = "quantity_defective" in df.columns

  work["_produced"] = _safe_num_series(work, "quantity_produced")
  work["_inspected"] = _safe_num_series(work, "quantity_inspected")
  work["_accepted"] = _safe_num_series(work, "quantity_accepted")
  work["_defective"] = _safe_num_series(work, "quantity_defective")

  agg_kwargs = {
      "records": (group_col, "size"),
  }
  if has_produced:
    agg_kwargs["quantity_produced"] = ("_produced", "sum")
  if has_inspected:
    agg_kwargs["quantity_inspected"] = ("_inspected", "sum")
  if has_accepted:
    agg_kwargs["quantity_accepted"] = ("_accepted", "sum")
  if has_defective:
    agg_kwargs["quantity_defective"] = ("_defective", "sum")

  summary = work.groupby(group_col, dropna=False, as_index=False).agg(**agg_kwargs)

  if has_inspected and has_defective:
    insp = summary["quantity_inspected"]
    defn = summary["quantity_defective"]
    if has_accepted:
      acc = summary["quantity_accepted"]
    else:
      acc = (insp - defn).clip(lower=0.0)
      summary["quantity_accepted"] = acc

    summary["rejection_rate_pct"] = np.where(
        insp > 0.0,
        np.round((defn / insp) * 100.0, 2),
        np.nan,
    )
    summary["acceptance_rate_pct"] = np.where(
        insp > 0.0,
        np.round((acc / insp) * 100.0, 2),
        np.nan,
    )
    summary = summary.sort_values(
        by=["rejection_rate_pct", "quantity_defective", "records"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)
  else:
    summary["rejection_rate_pct"] = np.nan
    summary["acceptance_rate_pct"] = np.nan
    summary = summary.sort_values(by="records", ascending=False).reset_index(drop=True)

  return summary


def build_defect_summary(df: pd.DataFrame) -> pd.DataFrame:
  """Summarize occurrences, defective/inspected quantities, and inspected-based rejection rate by defect."""
  if df.empty:
    return pd.DataFrame()

  group_col = None
  if "defect_type" in df.columns:
    group_col = "defect_type"
  elif "defect_category" in df.columns:
    group_col = "defect_category"

  if group_col is None:
    return pd.DataFrame()

  work = df.copy()
  work[group_col] = work[group_col].fillna("(Unspecified)").astype(str).str.strip()
  work.loc[work[group_col] == "", group_col] = "(Unspecified)"
  work["_inspected"] = _safe_num_series(work, "quantity_inspected")
  work["_defective"] = _safe_num_series(work, "quantity_defective")

  has_inspected = "quantity_inspected" in df.columns
  has_defective = "quantity_defective" in df.columns

  agg_kwargs = {
      "occurrence_records": (group_col, "size"),
  }
  if has_inspected:
    agg_kwargs["quantity_inspected"] = ("_inspected", "sum")
  if has_defective:
    agg_kwargs["quantity_defective"] = ("_defective", "sum")

  summary = work.groupby(group_col, dropna=False, as_index=False).agg(**agg_kwargs)

  if has_inspected and has_defective:
    insp = summary["quantity_inspected"]
    defn = summary["quantity_defective"]
    summary["rejection_rate_pct"] = np.where(
        insp > 0.0,
        np.round((defn / insp) * 100.0, 2),
        np.nan,
    )
    summary = summary.sort_values(
        by=["quantity_defective", "occurrence_records"],
        ascending=[False, False],
    ).reset_index(drop=True)
  else:
    summary = summary.sort_values(by="occurrence_records", ascending=False).reset_index(drop=True)

  return summary


def _collect_source_refs(df: pd.DataFrame, max_refs: int = 8) -> str:
  for col in ["batch_id", "_source_row"]:
    if col in df.columns:
      vals = [
          str(v).strip()
          for v in df[col].dropna().unique()
          if str(v).strip() != ""
      ]
      if vals:
        shown = vals[:max_refs]
        suffix = f" (+{len(vals) - max_refs} more)" if len(vals) > max_refs else ""
        return ", ".join(shown) + suffix
  return ""


def _build_prioritized_items(
    df: pd.DataFrame,
    by_machine: pd.DataFrame,
    by_supplier: pd.DataFrame,
    by_product: pd.DataFrame,
) -> List[PrioritizedItem]:
  """Generate statistical observation items for human QC review using inspected-quantity rates."""
  items: List[PrioritizedItem] = []

  candidates: List[Tuple[str, str, pd.DataFrame, str]] = [
      ("Machine / Equipment", "machine_id", by_machine, "machine_id"),
      ("Supplier / Vendor", "supplier", by_supplier, "supplier"),
      ("Product / Model", "product", by_product, "product"),
  ]

  for area_label, col_name, tbl, idx_col in candidates:
    if tbl.empty or "rejection_rate_pct" not in tbl.columns or col_name not in df.columns:
      continue

    valid = tbl.dropna(subset=["rejection_rate_pct"])
    if valid.empty:
      continue

    top_row = valid.iloc[0]
    rate = float(top_row["rejection_rate_pct"])
    if rate <= 0.0:
      continue

    entity_val = str(top_row[idx_col])
    sub_df = df[df[col_name].fillna("(Missing)").astype(str).str.strip() == entity_val]
    insp_qty = int(round(float(top_row["quantity_inspected"]))) if "quantity_inspected" in top_row else 0
    def_qty = int(round(float(top_row["quantity_defective"]))) if "quantity_defective" in top_row else 0
    rec_cnt = int(top_row["records"]) if "records" in top_row else len(sub_df)

    priority = "High" if rate >= 5.0 else ("Medium" if rate >= 2.0 else "Low")
    items.append(
        PrioritizedItem(
            rank=0,
            priority=priority,
            area=f"{area_label}: {entity_val}",
            observation=(
                f"Observed sample rejection rate of {rate:.2f}% ({def_qty:,} rejected out of "
                f"{insp_qty:,} inspected units) for {entity_val}."
            ),
            evidence=f"Sample rejection rate = {rate:.2f}% against inspected quantity ({def_qty:,}/{insp_qty:,}).",
            sample_size=f"{rec_cnt} record(s); {insp_qty:,} inspected units",
            source_refs=_collect_source_refs(sub_df),
            suggested_qc_action=(
                f"Review inspection records, sampling plan, and recent runs for {entity_val} "
                "with a qualified QC engineer prior to lot disposition or CAPA evaluation."
            ),
            caveat=(
                "Statistical observation based on inspected sample data only; not an automated "
                "pass/fail disposition or root-cause determination."
            ),
        )
    )

  priority_order = {"High": 0, "Medium": 1, "Low": 2}
  items.sort(key=lambda x: (priority_order.get(x.priority, 9), x.area))
  for idx, item in enumerate(items, start=1):
    item.rank = idx

  return items


def build_analysis_and_recommendations(
    df: pd.DataFrame,
    extra_column_analysis: Optional[Dict[str, dict]] = None,
) -> AnalysisBundle:
  """Build complete QC KPIs, group tables, defect summary, and prioritised review items."""
  _ = extra_column_analysis  # Reserved for future optional profiling hooks

  kpis = compute_overall_kpis(df)
  by_machine = build_group_summary(df, "machine_id")
  by_supplier = build_group_summary(df, "supplier")
  by_product = build_group_summary(df, "product")
  by_batch = build_group_summary(df, "batch_id")
  by_date = build_group_summary(df, "date")
  defect_summary = build_defect_summary(df)
  prioritized_items = _build_prioritized_items(df, by_machine, by_supplier, by_product)

  return AnalysisBundle(
      kpis=kpis,
      by_machine=by_machine,
      by_supplier=by_supplier,
      by_product=by_product,
      by_batch=by_batch,
      by_date=by_date,
      defect_summary=defect_summary,
      prioritized_items=prioritized_items,
  )
