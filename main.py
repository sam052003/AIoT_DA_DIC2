"""CLI entrypoint for the config-driven Interactive Machine Learning pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.export_web_data import build_web_payload, export_all_artifacts
from src.feature_selection import run_feature_selection_study
from src.modeling import build_model_catalog
from src.preprocessing import load_config, prepare_dataset

PROJECT_ROOT = Path(__file__).resolve().parent


def run_pipeline(config_path: str | Path) -> dict[str, Path]:
    """Execute the full offline CRISP-DM pipeline for a given problem config."""
    config = load_config(config_path)
    prepared = prepare_dataset(config, PROJECT_ROOT)
    fs_results = run_feature_selection_study(prepared)
    model_catalog, manual_supported = build_model_catalog(prepared, fs_results)
    payload = build_web_payload(prepared, fs_results, model_catalog, manual_supported)
    outputs = export_all_artifacts(prepared, payload, PROJECT_ROOT)

    rec = payload["recommended"]
    print(f"[{config['problem_id']}] {config['title']}")
    print(
        f"  Data: {payload['meta']['n_total']} rows "
        f"(train={payload['meta']['n_train']}, test={payload['meta']['n_test']}, "
        f"encoded_features={payload['meta']['n_encoded_features']})"
    )
    print(f"  Exported models: {len(model_catalog)} (manual_subset={manual_supported})")
    print(
        f"  Recommended (by outer 5-fold CV RMSE): {rec['method_name']} "
        f"-> {rec['selected_features']}"
    )
    print(
        f"  Outer CV RMSE: {rec['outer_cv_rmse_mean']:,.2f} ± {rec['outer_cv_rmse_std']:,.2f} | "
        f"Test RMSE: {rec['test_rmse']:,.2f} | Test MAE: {rec['test_mae']:,.2f} | "
        f"Test R²: {rec['test_r2']:.4f}"
    )
    print(f"  Web JSON: {outputs['web_data']}")
    print(f"  Results:  {outputs['summary_json'].parent}")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the config-driven Multiple Linear Regression & Feature Selection pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "startups.json",
        help="Path to the problem configuration JSON file.",
    )
    args = parser.parse_args()
    run_pipeline(args.config)


if __name__ == "__main__":
    main()
