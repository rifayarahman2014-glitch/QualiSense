from typing import Any, Dict, List, Optional, Tuple
import pandas as pd


def standardize_and_enrich(
    validated_df: pd.DataFrame,
    source_file: str,
    unmapped_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Standardize validated data into a consistent internal table while:
    - Preserving `_source_file`, `_source_sheet`, and `_source_row`
    - Keeping unmapped/extra source columns intact under `extra_<column_name>`
    - Computing `quantity_accepted` or `quantity_defective` ONLY when mathematically implied
      by valid non-negative quantities without inventing missing data.
    Returns `(standardized_df, extra_field_names)`.
    """
    df = validated_df.copy()
    df["_source_file"] = source_file

    # Ensure unmapped columns present in df are clearly retained as extra_<col>
    extra_cols: List[str] = []
    if unmapped_columns:
        for raw_col in unmapped_columns:
            if raw_col in df.columns:
                extra_name = f"extra_{raw_col}"
                if extra_name not in df.columns:
                    df[extra_name] = df[raw_col]
                extra_cols.append(extra_name)

    # Also detect any existing extra_* columns
    for col in df.columns:
        if col.startswith("extra_") and col not in extra_cols:
            extra_cols.append(col)

    # Derive quantity_accepted if quantity_produced and quantity_defective are both valid and accepted is missing
    if {"quantity_produced", "quantity_defective"}.issubset(df.columns):
        if "quantity_accepted" not in df.columns:
            df["quantity_accepted"] = pd.NA
        can_derive_acc = (
            df["quantity_accepted"].isna()
            & df["quantity_produced"].notna()
            & df["quantity_defective"].notna()
            & (df["quantity_produced"] >= df["quantity_defective"])
        )
        df.loc[can_derive_acc, "quantity_accepted"] = (
            df.loc[can_derive_acc, "quantity_produced"] - df.loc[can_derive_acc, "quantity_defective"]
        )

    # Derive quantity_defective if quantity_produced and quantity_accepted are both valid and defective is missing
    if {"quantity_produced", "quantity_accepted"}.issubset(df.columns):
        if "quantity_defective" not in df.columns:
            df["quantity_defective"] = pd.NA
        can_derive_def = (
            df["quantity_defective"].isna()
            & df["quantity_produced"].notna()
            & df["quantity_accepted"].notna()
            & (df["quantity_produced"] >= df["quantity_accepted"])
        )
        df.loc[can_derive_def, "quantity_defective"] = (
            df.loc[can_derive_def, "quantity_produced"] - df.loc[can_derive_def, "quantity_accepted"]
        )

    # Calculate row-level rejection_rate_pct ONLY when quantity_defective and quantity_produced (> 0) are valid
    if {"quantity_produced", "quantity_defective"}.issubset(df.columns):
        valid_rate = (
            df["quantity_produced"].notna()
            & df["quantity_defective"].notna()
            & (df["quantity_produced"] > 0)
            & (df["quantity_defective"] <= df["quantity_produced"])
        )
        df["rejection_rate_pct"] = pd.NA
        df.loc[valid_rate, "rejection_rate_pct"] = (
            df.loc[valid_rate, "quantity_defective"] / df.loc[valid_rate, "quantity_produced"]
        ) * 100.0

    # Order columns cleanly: metadata first, standard/calculated fields, then extra unmapped fields
    meta_cols = [c for c in ["_source_file", "_source_sheet", "_source_row", "_raw_date"] if c in df.columns]
    remaining_cols = [c for c in df.columns if c not in meta_cols and c not in extra_cols]
    ordered_cols = meta_cols + remaining_cols + extra_cols
    df = df[ordered_cols]

    return df, extra_cols


def analyze_extra_columns(df: pd.DataFrame, extra_cols: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Analyze unrecognized / extra columns locally using descriptive statistics (for numeric)
    or frequency distributions (for categorical/text) so they can be included in insights and exports.
    """
    analysis: Dict[str, Dict[str, Any]] = {}

    for col in extra_cols:
        if col not in df.columns:
            continue
        raw_name = col[len("extra_") :] if col.startswith("extra_") else col
        series = df[col]
        non_null = series.dropna()
        non_null = non_null[non_null.astype(str).str.strip() != ""]

        info: Dict[str, Any] = {
            "column_name": raw_name,
            "standardized_field": col,
            "non_null_count": int(len(non_null)),
            "missing_count": int(len(df) - len(non_null)),
            "data_type": "empty",
        }

        if len(non_null) == 0:
            analysis[raw_name] = info
            continue

        numeric_vals = pd.to_numeric(
            non_null.astype(str).str.replace(",", "", regex=False), errors="coerce"
        ).dropna()

        # Treat as numeric if at least 70% of non-null values parse as numbers
        if len(numeric_vals) >= 0.7 * len(non_null) and len(numeric_vals) > 0:
            info["data_type"] = "numeric"
            info["numeric_count"] = int(len(numeric_vals))
            info["min"] = round(float(numeric_vals.min()), 4)
            info["mean"] = round(float(numeric_vals.mean()), 4)
            info["max"] = round(float(numeric_vals.max()), 4)
            info["std"] = round(float(numeric_vals.std()), 4) if len(numeric_vals) > 1 else 0.0

            # Flag IQR outliers as observations to inspect (not root causes)
            if len(numeric_vals) >= 4:
                q1 = float(numeric_vals.quantile(0.25))
                q3 = float(numeric_vals.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    low_fence = q1 - 1.5 * iqr
                    high_fence = q3 + 1.5 * iqr
                    outlier_mask = (numeric_vals < low_fence) | (numeric_vals > high_fence)
                    outlier_indices = numeric_vals[outlier_mask].index.tolist()
                    outlier_rows = (
                        [int(r) for r in df.loc[outlier_indices, "_source_row"].tolist()]
                        if "_source_row" in df.columns
                        else []
                    )
                    info["iqr_outlier_count"] = int(outlier_mask.sum())
                    info["iqr_outlier_rows"] = outlier_rows
                else:
                    info["iqr_outlier_count"] = 0
                    info["iqr_outlier_rows"] = []
            else:
                info["iqr_outlier_count"] = 0
                info["iqr_outlier_rows"] = []
        else:
            info["data_type"] = "categorical"
            vc = non_null.astype(str).str.strip().value_counts()
            top_dist = {
                str(k): {"count": int(v), "pct": round(float(v) / len(non_null) * 100.0, 2)}
                for k, v in vc.head(10).items()
            }
            info["unique_values"] = int(vc.shape[0])
            info["top_distribution"] = top_dist

            # If rejection_rate_pct exists, show mean rejection rate by extra category when available
            if "rejection_rate_pct" in df.columns:
                rate_by_cat: Dict[str, Optional[float]] = {}
                for cat_val in vc.head(10).index:
                    sub = df.loc[non_null.astype(str).str.strip() == cat_val, "rejection_rate_pct"]
                    sub_num = pd.to_numeric(sub, errors="coerce").dropna()
                    rate_by_cat[str(cat_val)] = round(float(sub_num.mean()), 2) if len(sub_num) > 0 else None
                info["mean_rejection_rate_pct_by_value"] = rate_by_cat

        analysis[raw_name] = info

    return analysis