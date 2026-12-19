"""Export structured JSON for the static web dashboard and CSV summaries to results/."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.preprocessing import PreparedDataset


def _build_input_controls(prepared: PreparedDataset) -> dict[str, Any]:
    """Derive slider bounds and default values from the dataset and config."""
    num_controls: list[dict[str, Any]] = []
    for num in prepared.config["numerical_features"]:
        col = num["column"]
        series = prepared.raw_df[col]
        train_series = prepared.X_train_raw[col]
        min_val = float(series.min())
        max_val = float(series.max())
        span = max_val - min_val
        slider_max = float(num.get("slider_max", round(max_val * 1.1, 2) if span > 0 else max_val + 1))
        slider_min = float(num.get("slider_min", max(0.0, min_val) if min_val >= 0 else min_val))
        default_val = float(num.get("default_value", round(float(train_series.median()), 2)))
        step = float(num.get("step", round(span / 100.0, 4) if span > 0 else 1.0))

        num_controls.append(
            {
                "column": col,
                "label": num["label"],
                "short_label": num.get("short_label", col),
                "unit": num.get("unit", ""),
                "min": slider_min,
                "max": slider_max,
                "observed_min": min_val,
                "observed_max": max_val,
                "train_min": float(train_series.min()),
                "train_max": float(train_series.max()),
                "step": step,
                "default_value": default_val,
            }
        )

    cat_controls: list[dict[str, Any]] = []
    for cat in prepared.config["categorical_features"]:
        col = cat["column"]
        observed = sorted(prepared.raw_df[col].astype(str).unique().tolist())
        configured = cat.get("categories", [])
        if configured:
            options = [
                {"value": str(opt["value"]), "label": opt.get("label", str(opt["value"]))}
                for opt in configured
                if str(opt["value"]) in observed
            ]
        else:
            options = [{"value": val, "label": val} for val in observed]
        ref = str(cat.get("reference_category", options[0]["value"]))
        default_val = str(cat.get("default_value", ref))
        cat_controls.append(
            {
                "column": col,
                "label": cat["label"],
                "short_label": cat.get("short_label", col),
                "reference_category": ref,
                "default_value": default_val,
                "options": options,
            }
        )

    controls: dict[str, Any] = {"numerical": num_controls, "categorical": cat_controls}
    constraints = prepared.config.get("input_constraints")
    if constraints:
        controls["constraints"] = constraints
    return controls


def build_web_payload(
    prepared: PreparedDataset,
    fs_results: dict[str, Any],
    model_catalog: dict[str, dict[str, Any]],
    manual_supported: bool,
) -> dict[str, Any]:
    """Assemble the strict-JSON payload consumed by the static website."""
    config = prepared.config
    target = config["target"]
    split_cfg = config["split"]

    # Enrich method comparisons and k-progressions with test metrics from model_catalog.
    enriched_methods: list[dict[str, Any]] = []
    for item in fs_results["method_comparisons"]:
        model_metrics = model_catalog[item["subset_key"]]["metrics"]
        enriched_methods.append(
            {
                **item,
                "test_rmse": model_metrics["test_rmse"],
                "test_mae": model_metrics["test_mae"],
                "test_r2": model_metrics["test_r2"],
                "fixed_cv_rmse": model_metrics["fixed_cv_rmse"],
                "fixed_cv_r2": model_metrics["fixed_cv_r2"],
            }
        )

    enriched_progressions: dict[str, list[dict[str, Any]]] = {}
    for mid, rows in fs_results["progressions"].items():
        enriched_rows: list[dict[str, Any]] = []
        for row in rows:
            model_metrics = model_catalog[row["subset_key"]]["metrics"]
            enriched_rows.append(
                {
                    **row,
                    "test_rmse": model_metrics["test_rmse"],
                    "test_mae": model_metrics["test_mae"],
                    "test_r2": model_metrics["test_r2"],
                    "fixed_cv_rmse": model_metrics["fixed_cv_rmse"],
                    "fixed_cv_r2": model_metrics["fixed_cv_r2"],
                }
            )
        enriched_progressions[mid] = enriched_rows

    rec_method = next(
        m for m in enriched_methods if m["id"] == fs_results["recommended_method_id"]
    )

    return {
        "meta": {
            "problem_id": config["problem_id"],
            "problem_number": config.get("problem_number", ""),
            "title": config["title"],
            "subtitle": config.get("subtitle", ""),
            "description": config["description"],
            "data_source_label": config.get("data_source_label", ""),
            "data_source_url": config.get("data_source_url", ""),
            "target": target,
            "n_total": int(len(prepared.raw_df)),
            "n_train": int(len(prepared.X_train)),
            "n_test": int(len(prepared.X_test)),
            "n_raw_features": len(config["numerical_features"]) + len(config["categorical_features"]),
            "n_encoded_features": len(prepared.encoded_specs),
            "test_size": float(split_cfg.get("test_size", 0.2)),
            "random_state": int(split_cfg.get("random_state", 42)),
            "cv_folds": int(split_cfg.get("cv_folds", 5)),
            "limitations": config.get("limitations", []),
        },
        "capabilities": {
            "manual_subset_supported": manual_supported,
            "n_exported_models": len(model_catalog),
            "total_possible_subsets": (2 ** len(prepared.encoded_specs)) - 1,
            "exhaustive_meta": fs_results["exhaustive_meta"],
        },
        "encoded_features": [asdict(spec) for spec in prepared.encoded_specs],
        "input_controls": _build_input_controls(prepared),
        "recommended": {
            "method_id": rec_method["id"],
            "method_name": rec_method["name"],
            "subset_key": rec_method["subset_key"],
            "n_features": rec_method["n_features"],
            "selected_features": rec_method["selected_features"],
            "outer_cv_rmse_mean": rec_method["outer_cv_rmse_mean"],
            "outer_cv_rmse_std": rec_method["outer_cv_rmse_std"],
            "outer_cv_r2_mean": rec_method["outer_cv_r2_mean"],
            "test_rmse": rec_method["test_rmse"],
            "test_mae": rec_method["test_mae"],
            "test_r2": rec_method["test_r2"],
            "selection_criterion": "訓練集外層 5-fold CV RMSE 最低（平手時優先選擇特徵數較少之精簡模型）",
        },
        "methods": enriched_methods,
        "progressions": enriched_progressions,
        "models": model_catalog,
    }


def _update_registry(registry_path: Path, config: dict[str, Any], web_data_rel: str) -> None:
    """Register or update this problem in website/data/registry.json."""
    if registry_path.exists():
        with registry_path.open("r", encoding="utf-8") as fh:
            registry = json.load(fh)
    else:
        registry = {"default_problem": config["problem_id"], "problems": []}

    entry = {
        "id": config["problem_id"],
        "problem_number": config.get("problem_number", ""),
        "title": config["title"],
        "subtitle": config.get("subtitle", ""),
        "data_file": web_data_rel,
    }

    problems = [p for p in registry.get("problems", []) if p["id"] != config["problem_id"]]
    problems.append(entry)
    registry["problems"] = problems
    if not registry.get("default_problem"):
        registry["default_problem"] = config["problem_id"]

    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(registry, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def export_all_artifacts(
    prepared: PreparedDataset,
    payload: dict[str, Any],
    project_root: Path,
) -> dict[str, Path]:
    """Write JSON web artifact, registry update, and results/ summary files."""
    out_cfg = prepared.config["output"]
    results_dir = project_root / out_cfg["results_dir"]
    web_data_path = project_root / out_cfg["web_data_path"]
    registry_path = project_root / out_cfg["registry_path"]

    results_dir.mkdir(parents=True, exist_ok=True)
    web_data_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Strict JSON export for static website (allow_nan=False guarantees no NaN/Inf).
    web_json_str = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    web_data_path.write_text(web_json_str, encoding="utf-8")

    # 2. Update website/data/registry.json using relative path from website/.
    website_root = project_root / "website"
    rel_data = web_data_path.relative_to(website_root).as_posix()
    _update_registry(registry_path, prepared.config, rel_data)

    # 3. Export human-readable summary CSVs & JSON into results/problem_XX/.
    method_rows = [
        {
            "method_id": m["id"],
            "method": m["name"],
            "n_features": m["n_features"],
            "selected_features": ", ".join(m["selected_features"]),
            "outer_cv_rmse_mean": round(m["outer_cv_rmse_mean"], 4),
            "outer_cv_rmse_std": round(m["outer_cv_rmse_std"], 4),
            "outer_cv_r2_mean": round(m["outer_cv_r2_mean"], 6),
            "test_rmse": round(m["test_rmse"], 4),
            "test_mae": round(m["test_mae"], 4),
            "test_r2": round(m["test_r2"], 6),
        }
        for m in payload["methods"]
    ]
    method_csv = results_dir / "feature_selection_comparison.csv"
    pd.DataFrame(method_rows).to_csv(method_csv, index=False, encoding="utf-8-sig")

    subset_rows = [
        {
            "subset_key": key,
            "n_features": m["n_features"],
            "features": ", ".join(m["features"]),
            "fixed_cv_rmse": round(m["metrics"]["fixed_cv_rmse"], 4),
            "fixed_cv_r2": round(m["metrics"]["fixed_cv_r2"], 6),
            "test_rmse": round(m["metrics"]["test_rmse"], 4),
            "test_mae": round(m["metrics"]["test_mae"], 4),
            "test_r2": round(m["metrics"]["test_r2"], 6),
            "rank_deficient": m["rank_deficient"],
        }
        for key, m in payload["models"].items()
    ]
    subsets_csv = results_dir / "all_subsets_metrics.csv"
    pd.DataFrame(subset_rows).to_csv(subsets_csv, index=False, encoding="utf-8-sig")

    summary_json = results_dir / "evaluation_summary.json"
    summary_data = {
        "meta": payload["meta"],
        "capabilities": payload["capabilities"],
        "recommended": payload["recommended"],
        "recommended_model": payload["models"][payload["recommended"]["subset_key"]],
        "methods": method_rows,
    }
    summary_json.write_text(
        json.dumps(summary_data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "web_data": web_data_path,
        "registry": registry_path,
        "method_csv": method_csv,
        "subsets_csv": subsets_csv,
        "summary_json": summary_json,
    }
