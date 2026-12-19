"""Data loading, validation, splitting, and leak-free encoding utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class EncodedFeatureSpec:
    """Metadata describing a single encoded model column."""

    name: str
    label: str
    short_label: str
    source_column: str
    kind: str  # "numerical" or "categorical_dummy"
    category_value: str | None = None
    reference_category: str | None = None


@dataclass
class PreparedDataset:
    """Container for raw data, train/test splits, and encoding schema."""

    config: dict[str, Any]
    raw_df: pd.DataFrame
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    encoded_specs: list[EncodedFeatureSpec]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    X_all: pd.DataFrame
    y_all: pd.Series


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate a problem configuration JSON file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        config = json.load(fh)

    required_keys = [
        "problem_id",
        "title",
        "data_path",
        "target",
        "numerical_features",
        "categorical_features",
        "split",
        "output",
    ]
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")
    return config


def load_raw_dataset(config: dict[str, Any], project_root: Path) -> pd.DataFrame:
    """Load CSV/Excel dataset and verify required columns and missing values."""
    data_path = Path(config["data_path"])
    if not data_path.is_absolute():
        data_path = project_root / data_path
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    suffix = data_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(data_path)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(data_path)
    else:
        raise ValueError(f"Unsupported dataset format: {suffix}")

    target_col = config["target"]["column"]
    num_cols = [item["column"] for item in config["numerical_features"]]
    cat_cols = [item["column"] for item in config["categorical_features"]]
    expected = [target_col, *num_cols, *cat_cols]

    missing_cols = [col for col in expected if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    exclude_cols = set(config.get("exclude_columns", []))
    overlap = exclude_cols.intersection(set(num_cols + cat_cols))
    if overlap:
        raise ValueError(f"Excluded columns cannot also be model inputs: {sorted(overlap)}")

    selected_df = df[expected].copy()
    if selected_df.isna().any().any():
        na_counts = selected_df.isna().sum()
        na_dict = {col: int(cnt) for col, cnt in na_counts.items() if cnt > 0}
        raise ValueError(f"Dataset contains missing values: {na_dict}")

    for col in num_cols + [target_col]:
        selected_df[col] = pd.to_numeric(selected_df[col], errors="raise").astype(float)

    for cat in config["categorical_features"]:
        col = cat["column"]
        selected_df[col] = selected_df[col].astype(str).str.strip()

    return selected_df.reset_index(drop=True)


class CategoricalEncoder:
    """Deterministic One-Hot encoder fit strictly on training data.

    When the config declares explicit ``categories`` for a categorical column,
    the encoded feature names, order, and indices remain fixed across every CV
    training fold even if a fold lacks one or more declared categories.
    Unseen categories at transform time map to all-zero dummy columns without
    ever inspecting validation or test sets.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.encoded_specs: list[EncodedFeatureSpec] = []
        self._fitted = False

    def fit(self, X_raw: pd.DataFrame) -> "CategoricalEncoder":
        specs: list[EncodedFeatureSpec] = []

        for num in self.config["numerical_features"]:
            specs.append(
                EncodedFeatureSpec(
                    name=num["column"],
                    label=num["label"],
                    short_label=num.get("short_label", num["column"]),
                    source_column=num["column"],
                    kind="numerical",
                )
            )

        for cat in self.config["categorical_features"]:
            col = cat["column"]
            configured_items = cat.get("categories", [])
            configured_cats = [str(item["value"]) for item in configured_items]
            label_map = {
                str(item["value"]): item.get("label", str(item["value"]))
                for item in configured_items
            }
            short_label_map = {
                str(item["value"]): item.get("short_label", str(item["value"]))
                for item in configured_items
            }

            if configured_cats:
                # Preserve the declared category schema identically across all folds.
                categories = list(dict.fromkeys(configured_cats))
            else:
                # Fall back strictly to categories observed in the training fold only.
                categories = sorted(X_raw[col].astype(str).unique().tolist())

            if not categories:
                raise ValueError(f"No categories available to encode column '{col}'.")

            configured_ref = cat.get("reference_category")
            if configured_ref is not None and str(configured_ref) in categories:
                ref = str(configured_ref)
            else:
                ref = categories[0]

            for value in categories:
                if value == ref:
                    continue
                dummy_name = f"{col}_{value}"
                short_cat = cat.get("short_label", col)
                specs.append(
                    EncodedFeatureSpec(
                        name=dummy_name,
                        label=f"{short_cat}: {label_map.get(value, value)}",
                        short_label=short_label_map.get(value, f"{value}"),
                        source_column=col,
                        kind="categorical_dummy",
                        category_value=value,
                        reference_category=ref,
                    )
                )

        self.encoded_specs = specs
        self._fitted = True
        return self

    def transform(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("CategoricalEncoder must be fitted before transform().")

        columns: dict[str, np.ndarray] = {}
        for spec in self.encoded_specs:
            if spec.kind == "numerical":
                columns[spec.name] = X_raw[spec.source_column].astype(float).to_numpy()
            else:
                series = X_raw[spec.source_column].astype(str)
                columns[spec.name] = (series == spec.category_value).astype(float).to_numpy()

        return pd.DataFrame(columns, index=X_raw.index)

    def fit_transform(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X_raw).transform(X_raw)


def prepare_dataset(config: dict[str, Any], project_root: Path) -> PreparedDataset:
    """Load data, perform reproducible 80/20 split, and fit encoding on train only."""
    raw_df = load_raw_dataset(config, project_root)
    target_col = config["target"]["column"]
    input_cols = [
        *[item["column"] for item in config["numerical_features"]],
        *[item["column"] for item in config["categorical_features"]],
    ]

    X_raw = raw_df[input_cols].copy()
    y_all = raw_df[target_col].astype(float).copy()

    split_cfg = config["split"]
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y_all,
        test_size=float(split_cfg.get("test_size", 0.2)),
        random_state=int(split_cfg.get("random_state", 42)),
    )

    encoder = CategoricalEncoder(config)
    X_train = encoder.fit_transform(X_train_raw)
    X_test = encoder.transform(X_test_raw)
    X_all = encoder.transform(X_raw)

    return PreparedDataset(
        config=config,
        raw_df=raw_df,
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        y_train=y_train,
        y_test=y_test,
        encoded_specs=encoder.encoded_specs,
        X_train=X_train,
        X_test=X_test,
        X_all=X_all,
        y_all=y_all,
    )
