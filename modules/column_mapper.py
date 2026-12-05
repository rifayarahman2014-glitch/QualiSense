from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re
from typing import Dict, List, Optional, Tuple


STANDARD_FIELDS: Dict[str, str] = {
    "date": "Date",
    "batch_id": "Batch / Lot ID",
    "product": "Product / Model",
    "machine_id": "Machine / Equipment ID",
    "supplier": "Supplier / Vendor / Manufacturer",
    "quantity_produced": "Produced Quantity",
    "quantity_inspected": "Inspected Quantity",
    "quantity_accepted": "Accepted Quantity",
    "quantity_defective": "Defective / Rejected Quantity",
    "defect_type": "Defect / Failure Type",
    "defect_category": "Defect Category",
    "severity": "Severity",
    "result": "Inspection Result / Status",
    "ncr_ref": "NCR Reference",
}

SYNONYM_MAP: Dict[str, List[str]] = {
    "date": [
        "date",
        "inspection date",
        "production date",
        "mfg date",
        "manufacture date",
        "test date",
        "record date",
        "qc date",
    ],
    "batch_id": [
        "batch",
        "batch id",
        "batch no",
        "batch number",
        "lot",
        "lot no",
        "lot number",
        "lot id",
        "supplier batch",
    ],
    "product": [
        "product",
        "product name",
        "product id",
        "model",
        "item",
        "item name",
        "device",
        "device name",
        "part",
        "part name",
        "material",
        "material id",
        "material name",
    ],
    "machine_id": [
        "machine",
        "machine id",
        "machine no",
        "machine number",
        "equipment",
        "equipment id",
        "equipment no",
        "asset",
        "asset id",
        "line",
        "line id",
        "workstation",
    ],
    "supplier": [
        "supplier",
        "vendor",
        "manufacturer",
        "mfg",
        "source",
        "supplier name",
        "vendor name",
    ],
    "quantity_produced": [
        "produced",
        "produced qty",
        "produced quantity",
        "total qty",
        "total quantity",
        "quantity manufactured",
        "manufactured qty",
        "manufactured quantity",
        "output",
        "output qty",
        "quantity received",
        "received qty",
    ],
    "quantity_inspected": [
        "inspected",
        "inspected qty",
        "inspected quantity",
        "qty inspected",
        "quantity checked",
        "checked qty",
        "sample size",
    ],
    "quantity_accepted": [
        "accepted",
        "accepted qty",
        "accepted quantity",
        "qty accepted",
        "passed",
        "passed qty",
        "good qty",
        "ok qty",
    ],
    "quantity_defective": [
        "defects",
        "defect qty",
        "defect quantity",
        "defective",
        "defective qty",
        "defective quantity",
        "rejected",
        "rejected qty",
        "rejected quantity",
        "qty rejected",
        "ng",
        "ng qty",
        "fail qty",
        "failed qty",
        "scrap",
        "scrap qty",
    ],
    "defect_type": [
        "defect",
        "defect type",
        "defect name",
        "failure type",
        "failure mode",
        "rejection reason",
        "reject reason",
        "nonconformance",
        "non conformance",
        "issue",
    ],
    "defect_category": [
        "defect category",
        "category",
        "failure category",
        "issue category",
    ],
    "severity": [
        "severity",
        "criticality",
        "priority",
        "risk level",
    ],
    "result": [
        "result",
        "status",
        "final status",
        "inspection result",
        "disposition",
        "pass fail",
        "pass/fail",
    ],
    "ncr_ref": [
        "ncr",
        "ncr ref",
        "ncr reference",
        "ncr no",
        "ncr number",
    ],
}


@dataclass
class ColumnSuggestion:
    source_column: str
    suggested_field: Optional[str]
    confidence: float
    reason: str
    needs_confirmation: bool


@dataclass
class MappingResult:
    suggestions: List[ColumnSuggestion] = field(default_factory=list)
    initial_mapping: Dict[str, Optional[str]] = field(default_factory=dict)
    ambiguous_columns: List[ColumnSuggestion] = field(default_factory=list)
    unmapped_columns: List[str] = field(default_factory=list)


def normalize_header(col_name: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace, and normalize common abbreviations."""
    text = str(col_name).strip().lower()
    text = re.sub(r"[_\-./]+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    tokens = text.split()
    normalized_tokens = ["quantity" if t == "qty" else ("number" if t == "no" else t) for t in tokens]
    return " ".join(normalized_tokens)


def _similarity_score(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def suggest_column_mappings(
    headers: List[str],
    high_confidence_threshold: float = 0.85,
    low_confidence_threshold: float = 0.62,
) -> MappingResult:
    """
    Suggest mappings from raw source headers to standard internal fields.
    - Exact / normalized synonym match -> high confidence, no confirmation needed unless duplicate target.
    - Moderate similarity -> flagged for user confirmation (`needs_confirmation=True`).
    - Low similarity -> left unmapped (`None`) and reported in `unmapped_columns`.
    """
    suggestions: List[ColumnSuggestion] = []
    claimed_fields: Dict[str, str] = {}

    for col in headers:
        norm_col = normalize_header(col)
        best_field: Optional[str] = None
        best_score: float = 0.0
        best_reason: str = "No close match found in synonym rules."

        if not norm_col or norm_col.startswith("unnamed col"):
            suggestions.append(
                ColumnSuggestion(
                    source_column=col,
                    suggested_field=None,
                    confidence=0.0,
                    reason="Blank or unnamed source header.",
                    needs_confirmation=False,
                )
            )
            continue

        for std_field, synonyms in SYNONYM_MAP.items():
            for syn in synonyms:
                norm_syn = normalize_header(syn)
                if norm_col == norm_syn:
                    score = 1.0
                    reason = f"Exact normalized match with synonym '{syn}'."
                else:
                    score = _similarity_score(norm_col, norm_syn)
                    # Slight boost if synonym is a full token substring
                    if re.search(rf"\b{re.escape(norm_syn)}\b", norm_col):
                        score = min(0.95, max(score, 0.88))
                    reason = f"Similarity ({score:.2f}) with synonym '{syn}'."

                if score > best_score:
                    best_score = score
                    best_field = std_field
                    best_reason = reason

        if best_field is not None and best_score >= high_confidence_threshold:
            if best_field in claimed_fields:
                suggestions.append(
                    ColumnSuggestion(
                        source_column=col,
                        suggested_field=best_field,
                        confidence=round(best_score, 2),
                        reason=f"Target '{best_field}' already matched by '{claimed_fields[best_field]}'. Please confirm.",
                        needs_confirmation=True,
                    )
                )
            else:
                claimed_fields[best_field] = col
                suggestions.append(
                    ColumnSuggestion(
                        source_column=col,
                        suggested_field=best_field,
                        confidence=round(best_score, 2),
                        reason=best_reason,
                        needs_confirmation=False,
                    )
                )
        elif best_field is not None and best_score >= low_confidence_threshold:
            suggestions.append(
                ColumnSuggestion(
                    source_column=col,
                    suggested_field=best_field,
                    confidence=round(best_score, 2),
                    reason=f"Uncertain match ({best_reason}) Please confirm.",
                    needs_confirmation=True,
                )
            )
        else:
            suggestions.append(
                ColumnSuggestion(
                    source_column=col,
                    suggested_field=None,
                    confidence=round(best_score, 2),
                    reason=best_reason,
                    needs_confirmation=False,
                )
            )

    initial_mapping: Dict[str, Optional[str]] = {
        s.source_column: s.suggested_field for s in suggestions
    }
    ambiguous_columns = [s for s in suggestions if s.needs_confirmation]
    unmapped_columns = [
        s.source_column
        for s in suggestions
        if s.suggested_field is None and not s.needs_confirmation
    ]

    return MappingResult(
        suggestions=suggestions,
        initial_mapping=initial_mapping,
        ambiguous_columns=ambiguous_columns,
        unmapped_columns=unmapped_columns,
    )


def apply_confirmed_mapping(
    confirmed_mapping: Dict[str, Optional[str]],
) -> Tuple[Dict[str, str], List[str], Dict[str, List[str]]]:
    """
    Convert user-confirmed `{source_col: standard_field_or_None}` into:
    - active_rename_map: `{source_col: standard_field}` for non-empty mappings
    - unmapped_cols: list of source columns left unmapped
    - duplicate_targets: `{standard_field: [source_cols]}` if multiple source columns map to one field
    """
    active_rename_map: Dict[str, str] = {}
    unmapped_cols: List[str] = []
    target_to_sources: Dict[str, List[str]] = {}

    for src_col, std_field in confirmed_mapping.items():
        cleaned_target = std_field.strip() if isinstance(std_field, str) else ""
        if not cleaned_target or cleaned_target == "(Unmapped)":
            unmapped_cols.append(src_col)
            continue
        active_rename_map[src_col] = cleaned_target
        target_to_sources.setdefault(cleaned_target, []).append(src_col)

    duplicate_targets = {
        target: cols for target, cols in target_to_sources.items() if len(cols) > 1
    }
    return active_rename_map, unmapped_cols, duplicate_targets