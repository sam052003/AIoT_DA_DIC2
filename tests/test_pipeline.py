"""Practical automated tests for leakage prevention, JSON integrity, and Py/JS consistency."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.feature_selection import run_feature_selection_study
from src.modeling import fit_ols_subset, predict_from_exported_model
from src.preprocessing import CategoricalEncoder, load_config, prepare_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "startups.json"
WEB_JSON_PATH = PROJECT_ROOT / "website" / "data" / "startups.json"
APP_JS_PATH = PROJECT_ROOT / "website" / "app.js"


def _reject_non_finite_json(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant found: {token}")


def test_json_export_integrity_and_completeness() -> None:
    """Verify exported JSON has no NaN/Inf, all 6 methods, and all 31 subsets."""
    assert WEB_JSON_PATH.exists(), "Run main.py before executing tests."
    raw_text = WEB_JSON_PATH.read_text(encoding="utf-8")
    payload = json.loads(raw_text, parse_constant=_reject_non_finite_json)

    assert payload["meta"]["n_total"] == 50
    assert payload["meta"]["n_train"] == 40
    assert payload["meta"]["n_test"] == 10
    assert payload["meta"]["n_encoded_features"] == 5

    method_ids = {m["id"] for m in payload["methods"]}
    assert method_ids == {"baseline", "lasso", "elasticnet", "rfe", "sfs", "exhaustive"}

    models = payload["models"]
    assert len(models) == 31
    assert payload["capabilities"]["manual_subset_supported"] is True

    for key, model in models.items():
        metrics = model["metrics"]
        for metric_name in ("fixed_cv_rmse", "fixed_cv_r2", "test_rmse", "test_mae", "test_r2"):
            assert math.isfinite(metrics[metric_name]), f"{key}.{metric_name} is not finite"

        intercept = model["prediction_params"]["intercept"]
        assert f"{intercept:,.4f}" in model["equation"]
        for feat_name, coef in zip(
            model["features"], model["prediction_params"]["coefficients"][1:]
        ):
            assert feat_name in model["equation"]
            assert f"{abs(coef):,.4f}" in model["equation"]


def test_no_test_set_leakage_in_selection_and_fitting() -> None:
    """Perturbing the held-out test split must not change CV scores, selection, or OLS weights."""
    config = load_config(CONFIG_PATH)
    prepared = prepare_dataset(config, PROJECT_ROOT)
    baseline_fs = run_feature_selection_study(prepared)
    baseline_model = fit_ols_subset(prepared, [0, 1, 2])

    perturbed = replace(
        prepared,
        X_test=prepared.X_test * 99.0 + 12345.0,
        y_test=prepared.y_test * -50.0 + 999999.0,
    )
    perturbed_fs = run_feature_selection_study(perturbed)
    perturbed_model = fit_ols_subset(perturbed, [0, 1, 2])

    assert baseline_fs["recommended_method_id"] == perturbed_fs["recommended_method_id"]
    assert baseline_fs["recommended_subset_key"] == perturbed_fs["recommended_subset_key"]

    for m1, m2 in zip(baseline_fs["method_comparisons"], perturbed_fs["method_comparisons"]):
        assert m1["selected_features"] == m2["selected_features"]
        assert math.isclose(m1["outer_cv_rmse_mean"], m2["outer_cv_rmse_mean"], rel_tol=0, abs_tol=1e-12)

    assert np.allclose(
        baseline_model["prediction_params"]["coefficients"],
        perturbed_model["prediction_params"]["coefficients"],
        atol=1e-12,
    )


def test_encoder_ignores_unseen_test_category_without_leakage() -> None:
    """CategoricalEncoder fit strictly on train must not create columns from unseen test categories."""
    config = load_config(CONFIG_PATH)
    prepared = prepare_dataset(config, PROJECT_ROOT)
    encoder = CategoricalEncoder(config).fit(prepared.X_train_raw)

    unseen_test = prepared.X_test_raw.copy()
    unseen_test.iloc[0, unseen_test.columns.get_loc("State")] = "Texas"
    encoded_unseen = encoder.transform(unseen_test)

    assert list(encoded_unseen.columns) == [s.name for s in encoder.encoded_specs]
    assert encoded_unseen.iloc[0]["State_Florida"] == 0.0
    assert encoded_unseen.iloc[0]["State_New York"] == 0.0


def test_rank_deficient_subset_handled_without_nan_or_inf() -> None:
    """Rank-deficient design matrices must export None for invalid PI/VIF and remain strict JSON."""
    config = load_config(CONFIG_PATH)
    prepared = prepare_dataset(config, PROJECT_ROOT)

    # Inject an exact linear combination into a copy of X_train / X_test.
    X_tr_dup = prepared.X_train.copy()
    X_te_dup = prepared.X_test.copy()
    X_tr_dup["Administration"] = X_tr_dup["R&D Spend"] * 2.0
    X_te_dup["Administration"] = X_te_dup["R&D Spend"] * 2.0
    collinear = replace(prepared, X_train=X_tr_dup, X_test=X_te_dup)

    model = fit_ols_subset(collinear, [0, 1])
    assert model["rank_deficient"] is True
    assert model["prediction_params"]["pi_valid"] is False
    assert all(c["vif"] is None for c in model["coefficients"])
    json.dumps(model, allow_nan=False)


def test_python_statsmodels_and_javascript_prediction_consistency() -> None:
    """Browser JS computePrediction must match Python and statsmodels 95% PI exactly."""
    config = load_config(CONFIG_PATH)
    prepared = prepare_dataset(config, PROJECT_ROOT)
    payload = json.loads(WEB_JSON_PATH.read_text(encoding="utf-8"))

    test_cases = [
        {
            "subset_key": "0",
            "inputs": {
                "R&D Spend": 100000.0,
                "Administration": 120000.0,
                "Marketing Spend": 200000.0,
                "State": "California",
            },
        },
        {
            "subset_key": "0-1-2",
            "inputs": {
                "R&D Spend": 75000.0,
                "Administration": 110000.0,
                "Marketing Spend": 250000.0,
                "State": "Florida",
            },
        },
        {
            "subset_key": "0-1-2-3-4",
            "inputs": {
                "R&D Spend": 120000.0,
                "Administration": 140000.0,
                "Marketing Spend": 300000.0,
                "State": "New York",
            },
        },
        {
            "subset_key": "0-2-3",
            "inputs": {
                "R&D Spend": 50000.0,
                "Administration": 90000.0,
                "Marketing Spend": 150000.0,
                "State": "Florida",
            },
        },
    ]

    node_script = (
        "const fs = require('fs');"
        "const { computePrediction } = require(process.argv[1]);"
        "const payload = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));"
        "const cases = JSON.parse(process.argv[3]);"
        "const out = cases.map(c => computePrediction(payload.models[c.subset_key], payload.encoded_features, c.inputs));"
        "console.log(JSON.stringify(out));"
    )
    proc = subprocess.run(
        ["node", "-e", node_script, str(APP_JS_PATH), str(WEB_JSON_PATH), json.dumps(test_cases)],
        capture_output=True,
        text=True,
        check=True,
    )
    js_results = json.loads(proc.stdout)

    for case, js_res in zip(test_cases, js_results):
        model = payload["models"][case["subset_key"]]
        py_res = predict_from_exported_model(model, payload["encoded_features"], case["inputs"])

        # Compare against direct statsmodels OLS.get_prediction() on the training split.
        cols = model["features"]
        ols = sm.OLS(
            prepared.y_train, sm.add_constant(prepared.X_train[cols], has_constant="add")
        ).fit()
        enc_row = CategoricalEncoder(config).fit(prepared.X_train_raw).transform(
            pd.DataFrame([case["inputs"]])
        )
        sm_frame = ols.get_prediction(
            sm.add_constant(enc_row[cols], has_constant="add")
        ).summary_frame(alpha=0.05)

        sm_mean = float(sm_frame["mean"].iloc[0])
        sm_lo = float(sm_frame["obs_ci_lower"].iloc[0])
        sm_hi = float(sm_frame["obs_ci_upper"].iloc[0])

        assert math.isclose(py_res["prediction"], sm_mean, rel_tol=0, abs_tol=1e-6)
        assert math.isclose(js_res["prediction"], sm_mean, rel_tol=0, abs_tol=1e-6)
        assert math.isclose(py_res["pi_lower"], sm_lo, rel_tol=0, abs_tol=1e-6)
        assert math.isclose(js_res["pi_lower"], sm_lo, rel_tol=0, abs_tol=1e-6)
        assert math.isclose(py_res["pi_upper"], sm_hi, rel_tol=0, abs_tol=1e-6)
        assert math.isclose(js_res["pi_upper"], sm_hi, rel_tol=0, abs_tol=1e-6)
