"""OLS Multiple Linear Regression fitting, diagnostics, and browser-consistent prediction."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t as student_t
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.preprocessing import EncodedFeatureSpec, PreparedDataset


def _safe_float(value: Any) -> float | None:
    """Convert numeric scalar to finite float or None for strict JSON compliance."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _format_equation(
    target_col: str, intercept: float, terms: list[tuple[str, float]]
) -> str:
    """Format a readable OLS equation string matching the exact exported coefficients."""
    parts = [f"{target_col} = {intercept:,.4f}"]
    for name, coef in terms:
        sign = "+" if coef >= 0 else "-"
        parts.append(f"{sign} {abs(coef):,.4f} × {name}")
    return " ".join(parts)


def fit_ols_subset(
    prepared: PreparedDataset,
    feature_indices: list[int],
) -> dict[str, Any]:
    """Fit OLS on complete training split for one feature subset and compute diagnostics."""
    sorted_indices = sorted(feature_indices)
    subset_key = "-".join(str(i) for i in sorted_indices)
    specs: list[EncodedFeatureSpec] = [prepared.encoded_specs[i] for i in sorted_indices]
    col_names = [spec.name for spec in specs]

    X_tr = prepared.X_train[col_names]
    y_tr = prepared.y_train
    X_te = prepared.X_test[col_names]
    y_te = prepared.y_test

    design_tr = sm.add_constant(X_tr, has_constant="add")
    design_te = sm.add_constant(X_te, has_constant="add")
    design_np = design_tr.to_numpy(dtype=float)

    matrix_rank = int(np.linalg.matrix_rank(design_np))
    rank_deficient = matrix_rank < design_np.shape[1]

    fitted = sm.OLS(y_tr, design_tr).fit()
    test_preds = fitted.predict(design_te)
    train_preds = fitted.predict(design_tr)

    # Fixed-subset 5-fold CV on training split (for transparent comparison alongside nested CV).
    split_cfg = prepared.config["split"]
    kf = KFold(
        n_splits=int(split_cfg.get("cv_folds", 5)),
        shuffle=True,
        random_state=int(split_cfg.get("random_state", 42)),
    )
    fold_rmses: list[float] = []
    fold_r2s: list[float] = []
    for tr_pos, va_pos in kf.split(X_tr):
        ols = LinearRegression()
        ols.fit(X_tr.iloc[tr_pos], y_tr.iloc[tr_pos])
        va_pred = ols.predict(X_tr.iloc[va_pos])
        fold_rmses.append(float(np.sqrt(mean_squared_error(y_tr.iloc[va_pos], va_pred))))
        fold_r2s.append(float(r2_score(y_tr.iloc[va_pos], va_pred)))

    # Coefficient table with guarded p-values, CIs, and VIFs.
    ci_df = fitted.conf_int(alpha=0.05)
    spec_by_name = {spec.name: spec for spec in specs}
    coeff_rows: list[dict[str, Any]] = []

    for j, col in enumerate(design_tr.columns):
        is_const = col == "const"
        if is_const:
            label = "截距項 (Intercept)"
            short_label = "Intercept"
            vif_val = None
        else:
            spec = spec_by_name[col]
            label = spec.label
            short_label = spec.short_label
            if rank_deficient:
                vif_val = None
            else:
                try:
                    raw_vif = variance_inflation_factor(design_np, j)
                    vif_val = _safe_float(raw_vif)
                except Exception:
                    vif_val = None

        coef_val = _safe_float(fitted.params[col])
        se_val = None if rank_deficient else _safe_float(fitted.bse[col])
        t_val = None if rank_deficient else _safe_float(fitted.tvalues[col])
        p_val = None if rank_deficient else _safe_float(fitted.pvalues[col])
        ci_lo = None if rank_deficient else _safe_float(ci_df.loc[col, 0])
        ci_hi = None if rank_deficient else _safe_float(ci_df.loc[col, 1])

        coeff_rows.append(
            {
                "name": col,
                "label": label,
                "short_label": short_label,
                "coef": coef_val,
                "se": se_val,
                "t_stat": t_val,
                "p_value": p_val,
                "ci_lower": ci_lo,
                "ci_upper": ci_hi,
                "vif": vif_val,
            }
        )

    # Prediction interval parameters from the complete training-split OLS model.
    cov_arr = fitted.cov_params().to_numpy(dtype=float)
    df_resid = int(fitted.df_resid)
    mse_resid = _safe_float(fitted.mse_resid)
    cov_valid = bool(np.all(np.isfinite(cov_arr)))
    t95 = _safe_float(student_t.ppf(0.975, df_resid)) if df_resid > 0 else None

    pi_valid = bool(
        (not rank_deficient)
        and cov_valid
        and (df_resid > 0)
        and (mse_resid is not None)
        and (mse_resid >= 0.0)
        and (t95 is not None)
    )

    intercept = float(fitted.params["const"])
    feature_coefs = [float(fitted.params[name]) for name in col_names]
    equation = _format_equation(
        prepared.config["target"]["column"],
        intercept,
        list(zip(col_names, feature_coefs)),
    )

    test_points = [
        {
            "row_id": int(idx) + 1,
            "actual": float(y_te.loc[idx]),
            "predicted": float(test_preds.loc[idx]),
            "residual": float(y_te.loc[idx] - test_preds.loc[idx]),
        }
        for idx in X_te.index
    ]

    train_points = [
        {
            "row_id": int(idx) + 1,
            "actual": float(y_tr.loc[idx]),
            "predicted": float(train_preds.loc[idx]),
            "residual": float(y_tr.loc[idx] - train_preds.loc[idx]),
        }
        for idx in X_tr.index
    ]

    test_rmse = float(np.sqrt(mean_squared_error(y_te, test_preds)))
    test_mae = float(mean_absolute_error(y_te, test_preds))
    test_r2 = float(r2_score(y_te, test_preds))
    train_rmse = float(np.sqrt(mean_squared_error(y_tr, train_preds)))

    return {
        "subset_key": subset_key,
        "indices": sorted_indices,
        "n_features": len(sorted_indices),
        "features": col_names,
        "feature_labels": [spec.short_label for spec in specs],
        "rank_deficient": rank_deficient,
        "matrix_rank": matrix_rank,
        "diagnostics_note": (
            "偵測到設計矩陣存在完全共線性（rank-deficient），個別迴歸係數不具唯一可辨識之物理效果，因此標準誤、t 值、p 值、95% 信賴區間、VIF 與 95% 預測區間皆標示為不可計算（null）。此模型仍可產生最小平方法點預測值，但不代表有效的統計推論。"
            if rank_deficient
            else None
        ),
        "equation": equation,
        "metrics": {
            "fixed_cv_rmse": float(np.mean(fold_rmses)),
            "fixed_cv_rmse_std": float(np.std(fold_rmses, ddof=1)),
            "fixed_cv_r2": float(np.mean(fold_r2s)),
            "train_rmse": train_rmse,
            "train_r2": float(fitted.rsquared),
            "adjusted_r2": _safe_float(fitted.rsquared_adj),
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "test_r2": test_r2,
        },
        "coefficients": coeff_rows,
        "test_points": test_points,
        "train_points": train_points,
        "prediction_params": {
            "intercept": intercept,
            "feature_names": col_names,
            "coefficients": [intercept, *feature_coefs],
            "covariance": cov_arr.tolist() if pi_valid else None,
            "mse_resid": mse_resid if pi_valid else None,
            "df_resid": df_resid,
            "t95": t95 if pi_valid else None,
            "pi_valid": pi_valid,
        },
    }


def build_model_catalog(
    prepared: PreparedDataset,
    fs_results: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Fit OLS models for every needed subset (or all 2^p - 1 subsets when p is small)."""
    p = len(prepared.encoded_specs)
    fs_cfg = prepared.config.get("feature_selection", {})
    manual_limit = int(fs_cfg.get("manual_subset_feature_limit", 8))
    manual_supported = p <= manual_limit

    subset_index_sets: set[tuple[int, ...]] = set()
    if manual_supported:
        for k in range(1, p + 1):
            for combo in itertools.combinations(range(p), k):
                subset_index_sets.add(combo)
    else:
        for method in fs_results["method_comparisons"]:
            subset_index_sets.add(tuple(sorted(method["selected_indices"])))
        for prog_rows in fs_results["progressions"].values():
            for row in prog_rows:
                subset_index_sets.add(tuple(sorted(row["selected_indices"])))

    catalog: dict[str, dict[str, Any]] = {}
    for combo in sorted(subset_index_sets, key=lambda c: (len(c), c)):
        model_dict = fit_ols_subset(prepared, list(combo))
        catalog[model_dict["subset_key"]] = model_dict

    return catalog, manual_supported


def predict_from_exported_model(
    model_dict: dict[str, Any],
    encoded_specs: list[dict[str, Any]],
    raw_inputs: dict[str, Any],
) -> dict[str, Any]:
    """Exact mirror of browser-side linear prediction and 95% PI computation."""
    raw_vector: list[float] = []
    for spec in encoded_specs:
        if spec["kind"] == "numerical":
            raw_vector.append(float(raw_inputs[spec["source_column"]]))
        else:
            raw_vector.append(
                1.0 if str(raw_inputs[spec["source_column"]]) == str(spec["category_value"]) else 0.0
            )

    x_vec = np.array([1.0, *[raw_vector[i] for i in model_dict["indices"]]], dtype=float)
    params = model_dict["prediction_params"]
    beta = np.array(params["coefficients"], dtype=float)
    pred = float(x_vec @ beta)

    pi_lower = None
    pi_upper = None
    if params["pi_valid"] and params["covariance"] is not None:
        cov = np.array(params["covariance"], dtype=float)
        var_mean = float(x_vec @ cov @ x_vec)
        se_pred = math.sqrt(max(0.0, var_mean + float(params["mse_resid"])))
        margin = float(params["t95"]) * se_pred
        pi_lower = pred - margin
        pi_upper = pred + margin

    return {
        "prediction": pred,
        "pi_valid": bool(params["pi_valid"]),
        "pi_lower": pi_lower,
        "pi_upper": pi_upper,
    }
