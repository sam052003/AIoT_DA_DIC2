"""Focused regression tests for Problem 2 (Building Energy Efficiency) via Skill reuse."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.modeling import predict_from_exported_model
from src.preprocessing import CategoricalEncoder, load_config, prepare_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "energy_efficiency.json"
WEB_JSON_PATH = PROJECT_ROOT / "website" / "data" / "energy_efficiency.json"
REGISTRY_PATH = PROJECT_ROOT / "website" / "data" / "registry.json"
APP_JS_PATH = PROJECT_ROOT / "website" / "app.js"


def _reject_non_finite_json(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant found: {token}")


def test_energy_dataset_split_encoding_and_physical_identity() -> None:
    """Verify 768 rows, 614/154 split, 14 encoded features, Y2 excluded, and exact collinearity."""
    config = load_config(CONFIG_PATH)
    prepared = prepare_dataset(config, PROJECT_ROOT)

    assert len(prepared.raw_df) == 768
    assert len(prepared.X_train) == 614
    assert len(prepared.X_test) == 154
    assert len(prepared.encoded_specs) == 14

    encoded_names = [s.name for s in prepared.encoded_specs]
    assert "Cooling Load" not in encoded_names
    assert not any("Cooling" in name for name in encoded_names)

    # Verify exact geometric identity directly on the dataset.
    diff = np.abs(
        prepared.raw_df["Surface Area"]
        - (prepared.raw_df["Wall Area"] + 2.0 * prepared.raw_df["Roof Area"])
    )
    assert float(diff.max()) == 0.0

    # Verify stable categorical schema even if a fold lacks Orientation == "5" or Glazing Dist == "5".
    fold_sparse = prepared.X_train_raw[
        (prepared.X_train_raw["Orientation"] != "5")
        & (prepared.X_train_raw["Glazing Area Distribution"] != "5")
    ].copy()
    enc_sparse = CategoricalEncoder(config).fit(fold_sparse)
    assert [s.name for s in enc_sparse.encoded_specs] == encoded_names


def test_energy_json_caps_rank_deficiency_and_registry() -> None:
    """Verify strict JSON, 6 methods, exhaustive cap, disabled manual mode, rank deficiency, and registry."""
    assert WEB_JSON_PATH.exists(), "Run main.py --config configs/energy_efficiency.json first."
    payload = json.loads(
        WEB_JSON_PATH.read_text(encoding="utf-8"), parse_constant=_reject_non_finite_json
    )

    assert payload["meta"]["n_total"] == 768
    assert payload["meta"]["n_train"] == 614
    assert payload["meta"]["n_test"] == 154
    assert payload["meta"]["n_encoded_features"] == 14
    assert payload["meta"]["target"]["column"] == "Heating Load"

    method_ids = {m["id"] for m in payload["methods"]}
    assert method_ids == {"baseline", "lasso", "elasticnet", "rfe", "sfs", "exhaustive"}

    # Exhaustive search cap and manual subset disable.
    caps = payload["capabilities"]
    assert caps["manual_subset_supported"] is False
    exh = caps["exhaustive_meta"]
    assert exh["capped"] is True
    assert exh["evaluated_ks"] == [1, 2, 3, 4]
    assert exh["subsets_evaluated"] == 1470
    assert exh["total_possible_subsets"] == 16383
    assert [row["k"] for row in payload["progressions"]["exhaustive"]] == [1, 2, 3, 4]

    # Rank-deficient Baseline (includes Surface Area, Wall Area, and Roof Area).
    baseline_key = "-".join(str(i) for i in range(14))
    baseline_model = payload["models"][baseline_key]
    assert baseline_model["rank_deficient"] is True
    assert baseline_model["prediction_params"]["pi_valid"] is False
    assert baseline_model["prediction_params"]["covariance"] is None
    for coeff in baseline_model["coefficients"]:
        assert coeff["se"] is None
        assert coeff["p_value"] is None
        assert coeff["vif"] is None

    # Full-rank recommended model must have valid PI and finite diagnostics.
    rec_model = payload["models"][payload["recommended"]["subset_key"]]
    assert rec_model["rank_deficient"] is False
    assert rec_model["prediction_params"]["pi_valid"] is True
    assert all(math.isfinite(rec_model["metrics"][m]) for m in ("test_rmse", "test_mae", "test_r2"))

    # Registry preserves both Problem 1 and Problem 2.
    registry = json.loads(
        REGISTRY_PATH.read_text(encoding="utf-8"), parse_constant=_reject_non_finite_json
    )
    reg_ids = {p["id"] for p in registry["problems"]}
    assert {"startups", "energy_efficiency"}.issubset(reg_ids)


def test_energy_python_statsmodels_and_javascript_prediction_consistency() -> None:
    """Verify JS computePrediction matches Python & statsmodels for full-rank and rank-deficient subsets."""
    config = load_config(CONFIG_PATH)
    prepared = prepare_dataset(config, PROJECT_ROOT)
    payload = json.loads(WEB_JSON_PATH.read_text(encoding="utf-8"))

    rec_key = payload["recommended"]["subset_key"]
    exh_key = next(m for m in payload["methods"] if m["id"] == "exhaustive")["subset_key"]
    baseline_key = "-".join(str(i) for i in range(14))

    physically_valid_building = {
        "Relative Compactness": 0.79,
        "Surface Area": 637.0,
        "Wall Area": 343.0,
        "Roof Area": 147.0,
        "Overall Height": 7.0,
        "Orientation": "3",
        "Glazing Area": 0.25,
        "Glazing Area Distribution": "2",
    }
    no_glazing_building = {
        "Relative Compactness": 0.71,
        "Surface Area": 710.5,
        "Wall Area": 269.5,
        "Roof Area": 220.5,
        "Overall Height": 3.5,
        "Orientation": "5",
        "Glazing Area": 0.0,
        "Glazing Area Distribution": "0",
    }

    test_cases = [
        {"subset_key": rec_key, "inputs": physically_valid_building},
        {"subset_key": rec_key, "inputs": no_glazing_building},
        {"subset_key": exh_key, "inputs": physically_valid_building},
        {"subset_key": baseline_key, "inputs": physically_valid_building},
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

    enc_full = CategoricalEncoder(config).fit(prepared.X_train_raw)

    for case, js_res in zip(test_cases, js_results):
        model = payload["models"][case["subset_key"]]
        py_res = predict_from_exported_model(model, payload["encoded_features"], case["inputs"])

        assert math.isclose(js_res["prediction"], py_res["prediction"], rel_tol=0, abs_tol=1e-6)
        assert js_res["pi_valid"] is py_res["pi_valid"]

        cols = model["features"]
        ols = sm.OLS(
            prepared.y_train, sm.add_constant(prepared.X_train[cols], has_constant="add")
        ).fit()
        enc_row = enc_full.transform(pd.DataFrame([case["inputs"]]))
        sm_frame = ols.get_prediction(
            sm.add_constant(enc_row[cols], has_constant="add")
        ).summary_frame(alpha=0.05)

        sm_mean = float(sm_frame["mean"].iloc[0])
        assert math.isclose(js_res["prediction"], sm_mean, rel_tol=0, abs_tol=1e-6)

        if model["rank_deficient"]:
            assert js_res["pi_valid"] is False
            assert js_res["pi_lower"] is None
            assert js_res["pi_upper"] is None
        else:
            sm_lo = float(sm_frame["obs_ci_lower"].iloc[0])
            sm_hi = float(sm_frame["obs_ci_upper"].iloc[0])
            assert math.isclose(py_res["pi_lower"], sm_lo, rel_tol=0, abs_tol=1e-6)
            assert math.isclose(js_res["pi_lower"], sm_lo, rel_tol=0, abs_tol=1e-6)
            assert math.isclose(py_res["pi_upper"], sm_hi, rel_tol=0, abs_tol=1e-6)
            assert math.isclose(js_res["pi_upper"], sm_hi, rel_tol=0, abs_tol=1e-6)
