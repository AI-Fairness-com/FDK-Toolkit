"""
fdk_shap.py - SHAP-based explainability fairness metrics for the FDK(TM) Toolkit.

FDK audits a model from its predictions file, not from the model itself. To
compute real Shapley values it therefore uses a global surrogate: a tree
ensemble is trained to reproduce the audited model's own predictions
(Craven and Shavlik, 1996), and exact SHAP values of that surrogate are
computed with TreeExplainer (Lundberg et al., 2020), the tree-specific
algorithm for the SHAP values defined by Lundberg and Lee (2017).

An explanation of a surrogate describes the audited model only as far as the
surrogate reproduces it. Fidelity, the share of held-out rows on which the
surrogate's decision agrees with the audited model's decision (Craven and
Shavlik, 1996), is therefore always reported, and the metrics are returned
as None when fidelity is below FIDELITY_THRESHOLD.

Metric definitions follow The AI Fairness Diagnostic Kit (Tavakoli, 2026),
Appendix C, Equations C.64 to C.66:
  feature_attribution_bias    = mean |SHAP| of the sensitive attribute     (C.64)
  group_shap_disparity        = mean SHAP(feature, group A)
                                - mean SHAP(feature, group B)              (C.65)
  shap_feature_importance_gap = | mean |SHAP|(feature, group A)
                                  - mean |SHAP|(feature, group B) |        (C.66)
With more than two groups, C.65 and C.66 use the largest difference between
any two groups. Each is reported for the feature where it is largest, and the
per-feature values are returned in the details.

The surrogate reproduces the audited model's decisions (y_pred, 0 or 1), the
outputs whose fairness is being audited, so SHAP values are in units of the
share of positive decisions and lie between -1 and 1.

References
- Craven, M.W. and Shavlik, J.W. (1996) Extracting tree-structured
  representations of trained networks. Advances in Neural Information
  Processing Systems 8, pp. 24-30.
- Lundberg, S.M. and Lee, S.-I. (2017) A unified approach to interpreting
  model predictions. Advances in Neural Information Processing Systems 30.
- Lundberg, S.M., Erion, G., Chen, H. et al. (2020) From local explanations
  to global understanding with explainable AI for trees. Nature Machine
  Intelligence, 2, pp. 56-67.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Project choices (not published standards); stated so they can be audited.
FIDELITY_THRESHOLD = 0.90   # minimum held-out decision agreement
MIN_ROWS = 50               # smallest file for which a surrogate is fitted
MAX_FIT_ROWS = 20000        # rows used to fit the surrogate (random sample if larger)
MAX_EXPLAIN_ROWS = 2000     # rows explained (random sample if larger)
RANDOM_STATE = 42

RESERVED_COLUMNS = {"group", "y_true", "y_pred", "y_prob", "timestamp"}

SHAP_METRIC_NAMES = (
    "feature_attribution_bias",
    "group_shap_disparity",
    "shap_feature_importance_gap",
)


def _empty_result(reason: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {name: None for name in SHAP_METRIC_NAMES}
    result["shap_details"] = {"computed": False, "reason": reason}
    return result


def _encode(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn every column into numbers a tree can split on.

    Numeric columns are kept (missing values set to the median); other
    columns are coded as categories, so each original column keeps exactly
    one SHAP value.
    """
    encoded = pd.DataFrame(index=frame.index)
    for col in frame.columns:
        series = frame[col]
        if pd.api.types.is_numeric_dtype(series):
            encoded[col] = series.fillna(series.median()).astype(float)
        else:
            encoded[col] = series.astype("category").cat.codes.astype(float)
    return encoded


def _largest_group_difference(values_by_group: Dict[str, float]) -> float:
    vals = [v for v in values_by_group.values() if v is not None]
    return float(max(vals) - min(vals)) if len(vals) >= 2 else 0.0


def calculate_shap_fairness_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute C.64 to C.66 from a predictions file.

    Expects the FDK columns 'group' and 'y_pred' (a 'y_prob' column is not used),
    plus the model's input features as extra columns. The sensitive
    attribute ('group') is included as a surrogate input so that its
    attribution (C.64) can be measured.
    """
    if "group" not in df.columns or "y_pred" not in df.columns:
        return _empty_result("The file has no 'group' or 'y_pred' column.")

    feature_cols: List[str] = [c for c in df.columns if c not in RESERVED_COLUMNS]
    if not feature_cols:
        return _empty_result(
            "The file has no input-feature columns, so SHAP values cannot be "
            "computed. Add the model's input features to the file."
        )

    data = df.dropna(subset=["group", "y_pred"]).copy()
    if len(data) > MAX_FIT_ROWS:
        data = data.sample(n=MAX_FIT_ROWS, random_state=RANDOM_STATE)
    if data["group"].nunique() < 2:
        return _empty_result("Fewer than two groups are present.")
    if len(data) < MIN_ROWS:
        return _empty_result(f"Fewer than {MIN_ROWS} rows are present.")

    X = _encode(data[feature_cols + ["group"]])
    decision = pd.to_numeric(data["y_pred"], errors="coerce").fillna(0).astype(float)
    target = decision
    output_units = "share of positive decisions (y_pred)"

    # Fidelity on held-out rows (Craven and Shavlik, 1996).
    X_tr, X_te, t_tr, t_te, d_tr, d_te = train_test_split(
        X, target, decision, test_size=0.25, random_state=RANDOM_STATE,
        stratify=decision if decision.nunique() > 1 else None)
    surrogate = RandomForestRegressor(
        n_estimators=50, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE)
    surrogate.fit(X_tr, t_tr)
    surrogate_decision = (surrogate.predict(X_te) >= 0.5).astype(float)
    fidelity = float((surrogate_decision == d_te.values).mean())

    details: Dict[str, Any] = {
        "computed": True,
        "method": "TreeExplainer SHAP on a random-forest surrogate of the audited model",
        "output_units": output_units,
        "fidelity": round(fidelity, 4),
        "fidelity_threshold": FIDELITY_THRESHOLD,
        "rows_used": int(len(data)),
        "rows_in_file": int(len(df)),
    }
    if fidelity < FIDELITY_THRESHOLD:
        result = _empty_result(
            f"Surrogate fidelity {fidelity:.1%} is below {FIDELITY_THRESHOLD:.0%}; "
            "its SHAP values would not describe the audited model reliably.")
        result["shap_details"].update(
            {"fidelity": round(fidelity, 4), "fidelity_threshold": FIDELITY_THRESHOLD})
        return result

    # Refit on all rows, then explain (a sample of) all rows.
    surrogate.fit(X, target)
    X_explain = X
    if len(X) > MAX_EXPLAIN_ROWS:
        X_explain = X.sample(n=MAX_EXPLAIN_ROWS, random_state=RANDOM_STATE)
        details["rows_explained"] = MAX_EXPLAIN_ROWS
    explainer = shap.TreeExplainer(surrogate)
    phi = pd.DataFrame(explainer.shap_values(X_explain),
                       columns=X.columns, index=X_explain.index)
    groups = data.loc[X_explain.index, "group"].astype(str)

    # C.64: reliance on the sensitive attribute.
    fab = float(phi["group"].abs().mean())

    # C.65 and C.66, per feature (the sensitive attribute itself excluded).
    disparity_by_feature: Dict[str, float] = {}
    gap_by_feature: Dict[str, float] = {}
    for col in feature_cols:
        mean_signed = {g: float(phi.loc[groups == g, col].mean()) for g in groups.unique()}
        mean_abs = {g: float(phi.loc[groups == g, col].abs().mean()) for g in groups.unique()}
        disparity_by_feature[col] = _largest_group_difference(mean_signed)
        gap_by_feature[col] = _largest_group_difference(mean_abs)

    top_disp = max(disparity_by_feature, key=disparity_by_feature.get)
    top_gap = max(gap_by_feature, key=gap_by_feature.get)
    details.update({
        "group_shap_disparity_feature": top_disp,
        "shap_feature_importance_gap_feature": top_gap,
        "group_shap_disparity_by_feature": {k: round(v, 6) for k, v in disparity_by_feature.items()},
        "shap_feature_importance_gap_by_feature": {k: round(v, 6) for k, v in gap_by_feature.items()},
        "mean_abs_shap_by_feature": {k: round(float(phi[k].abs().mean()), 6) for k in X.columns},
    })
    return {
        "feature_attribution_bias": fab,
        "group_shap_disparity": disparity_by_feature[top_disp],
        "shap_feature_importance_gap": gap_by_feature[top_gap],
        "shap_details": details,
    }
