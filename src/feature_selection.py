"""Leak-free feature selection methods and nested cross-validation evaluation."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE, RFECV
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import CategoricalEncoder, PreparedDataset

ALGORITHM_SPECS: list[dict[str, str]] = [
    {
        "id": "baseline",
        "name": "Baseline (All Features)",
        "short_name": "Baseline",
        "category": "基準模型",
        "description": "保留所有編碼後特徵並直接擬合多元線性迴歸（OLS），作為特徵選擇之對照基準。",
    },
    {
        "id": "lasso",
        "name": "Lasso (L1)",
        "short_name": "Lasso",
        "category": "嵌入式（Embedded）",
        "description": "在訓練折內先進行標準化，再透過 LassoCV（L1 正則化）將不重要係數壓縮為零，並依標準化係數絕對值排序挑選特徵，最後以 OLS 重建線性迴歸。",
    },
    {
        "id": "elasticnet",
        "name": "ElasticNet (L1 + L2)",
        "short_name": "ElasticNet",
        "category": "嵌入式（Embedded）",
        "description": "結合 L1 稀疏選特徵與 L2 共線性穩定特性，在訓練折內以 ElasticNetCV 排序特徵後，以 OLS 擬合最終迴歸模型。",
    },
    {
        "id": "rfe",
        "name": "RFE (Recursive Feature Elimination)",
        "short_name": "RFE",
        "category": "包裝式（Wrapper）",
        "description": "在標準化後的訓練資料上反覆擬合線性迴歸並逐一移除權重最弱的特徵，依遞迴消除名次決定不同 k 值子集合。",
    },
    {
        "id": "sfs",
        "name": "SFS (Sequential Forward Selection)",
        "short_name": "SFS",
        "category": "包裝式（Wrapper）",
        "description": "從空集合出發，每一步貪婪加入使訓練集內部 5-fold CV RMSE 降幅最大的特徵，逐步建構 k = 1..p 特徵路徑。",
    },
    {
        "id": "exhaustive",
        "name": "Exhaustive Feature Selection",
        "short_name": "Exhaustive",
        "category": "窮舉搜尋（Best Subset）",
        "description": "在訓練集內以內部 5-fold CV RMSE 評估所有非空特徵子集合（大特徵空間依設定套用明確組合上限，不以其他演算法暗中替代）。",
    },
]


def _make_kf(n_splits: int, random_state: int) -> KFold:
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _ols_cv_rmse(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    col_indices: tuple[int, ...] | list[int],
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    """Fast, exact OLS CV RMSE using lstsq with intercept column."""
    X_sub = X_arr[:, list(col_indices)]
    rmses: list[float] = []
    for tr_idx, va_idx in splits:
        X_tr = np.column_stack([np.ones(len(tr_idx)), X_sub[tr_idx]])
        X_va = np.column_stack([np.ones(len(va_idx)), X_sub[va_idx]])
        beta, *_ = np.linalg.lstsq(X_tr, y_arr[tr_idx], rcond=None)
        preds = X_va @ beta
        rmses.append(float(np.sqrt(np.mean((y_arr[va_idx] - preds) ** 2))))
    return float(np.mean(rmses))


def _abs_corr_tiebreaker(X_df: pd.DataFrame, y_ser: pd.Series) -> np.ndarray:
    """Compute absolute Pearson correlation on training data only for deterministic tie-breaking."""
    y_arr = y_ser.to_numpy(dtype=float)
    y_std = np.std(y_arr)
    scores = np.zeros(X_df.shape[1], dtype=float)
    if y_std == 0:
        return scores
    for j in range(X_df.shape[1]):
        x_arr = X_df.iloc[:, j].to_numpy(dtype=float)
        x_std = np.std(x_arr)
        if x_std > 0:
            scores[j] = abs(float(np.corrcoef(x_arr, y_arr)[0, 1]))
    return scores


def _rank_from_linear_cv(
    estimator_name: str,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    cv_folds: int,
    random_state: int,
) -> tuple[list[int], list[int]]:
    """Fit StandardScaler + LassoCV/ElasticNetCV strictly on X_tr.

    Returns:
      - auto_selected: indices with |coef| > 1e-8 (fallback to top-1 if all zero)
      - ranked_order: all feature indices ordered from most to least important
    """
    inner_cv = _make_kf(cv_folds, random_state)
    if estimator_name == "lasso":
        model = LassoCV(cv=inner_cv, random_state=random_state, max_iter=50000)
    elif estimator_name == "elasticnet":
        model = ElasticNetCV(
            l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99],
            cv=inner_cv,
            random_state=random_state,
            max_iter=50000,
        )
    else:
        raise ValueError(f"Unsupported regularized estimator: {estimator_name}")

    pipe = Pipeline([("scaler", StandardScaler()), ("reg", model)])
    pipe.fit(X_tr, y_tr)

    coefs = np.abs(pipe.named_steps["reg"].coef_)
    corrs = _abs_corr_tiebreaker(X_tr, y_tr)
    p = X_tr.shape[1]

    ranked_order = sorted(range(p), key=lambda idx: (-coefs[idx], -corrs[idx], idx))
    auto_selected = sorted([idx for idx in range(p) if coefs[idx] > 1e-8])
    if not auto_selected:
        auto_selected = [ranked_order[0]]

    return auto_selected, ranked_order


def _rfe_selection(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    cv_folds: int,
    random_state: int,
) -> tuple[list[int], dict[int, list[int]]]:
    """Run RFECV for automatic subset and RFE(k) for k = 1..p strictly on X_tr."""
    p = X_tr.shape[1]
    inner_cv = _make_kf(cv_folds, random_state)

    rfecv_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "selector",
                RFECV(
                    estimator=LinearRegression(),
                    step=1,
                    cv=inner_cv,
                    scoring="neg_root_mean_squared_error",
                    min_features_to_select=1,
                ),
            ),
        ]
    )
    rfecv_pipe.fit(X_tr, y_tr)
    support = rfecv_pipe.named_steps["selector"].support_
    auto_selected = [idx for idx, flag in enumerate(support) if bool(flag)]

    by_k: dict[int, list[int]] = {}
    for k in range(1, p + 1):
        if k == p:
            by_k[k] = list(range(p))
        else:
            rfe_pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "selector",
                        RFE(estimator=LinearRegression(), n_features_to_select=k, step=1),
                    ),
                ]
            )
            rfe_pipe.fit(X_tr, y_tr)
            by_k[k] = [
                idx
                for idx, flag in enumerate(rfe_pipe.named_steps["selector"].support_)
                if bool(flag)
            ]

    return auto_selected, by_k


def _sfs_selection(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    cv_folds: int,
    random_state: int,
) -> tuple[list[int], dict[int, list[int]]]:
    """Greedy Sequential Forward Selection using inner CV RMSE on X_tr only."""
    p = X_tr.shape[1]
    X_arr = X_tr.to_numpy(dtype=float)
    y_arr = y_tr.to_numpy(dtype=float)
    inner_splits = list(_make_kf(cv_folds, random_state).split(X_arr))

    chosen: list[int] = []
    remaining = list(range(p))
    by_k: dict[int, list[int]] = {}
    best_rmse = float("inf")
    best_subset: list[int] = []

    for k in range(1, p + 1):
        best_cand = None
        best_cand_rmse = float("inf")
        for cand in remaining:
            trial = chosen + [cand]
            rmse = _ols_cv_rmse(X_arr, y_arr, trial, inner_splits)
            if rmse < best_cand_rmse - 1e-12:
                best_cand_rmse = rmse
                best_cand = cand
        assert best_cand is not None
        chosen.append(best_cand)
        remaining.remove(best_cand)
        subset_sorted = sorted(chosen)
        by_k[k] = subset_sorted
        if best_cand_rmse < best_rmse - 1e-12:
            best_rmse = best_cand_rmse
            best_subset = subset_sorted

    return best_subset, by_k


def _exhaustive_selection(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    cv_folds: int,
    random_state: int,
    full_feature_limit: int,
    max_k_when_capped: int,
) -> tuple[list[int], dict[int, list[int]], dict[str, Any]]:
    """Exhaustive Best Subset selection using inner CV RMSE on X_tr only.

    When p <= full_feature_limit, evaluates all 2^p - 1 non-empty subsets.
    When p > full_feature_limit, explicitly caps search at k <= max_k_when_capped
    (plus full baseline k = p for reference) and records the cap transparently.
    """
    p = X_tr.shape[1]
    X_arr = X_tr.to_numpy(dtype=float)
    y_arr = y_tr.to_numpy(dtype=float)
    inner_splits = list(_make_kf(cv_folds, random_state).split(X_arr))

    capped = p > full_feature_limit
    evaluated_ks = list(range(1, min(p, max_k_when_capped) + 1)) if capped else list(range(1, p + 1))

    by_k: dict[int, list[int]] = {}
    best_rmse = float("inf")
    best_subset: list[int] = []
    subsets_evaluated = 0

    for k in evaluated_ks:
        best_k_rmse = float("inf")
        best_k_subset: tuple[int, ...] = ()
        for combo in itertools.combinations(range(p), k):
            subsets_evaluated += 1
            rmse = _ols_cv_rmse(X_arr, y_arr, combo, inner_splits)
            if rmse < best_k_rmse - 1e-12:
                best_k_rmse = rmse
                best_k_subset = combo
        by_k[k] = list(best_k_subset)
        if best_k_rmse < best_rmse - 1e-12:
            best_rmse = best_k_rmse
            best_subset = list(best_k_subset)

    meta = {
        "capped": capped,
        "evaluated_ks": evaluated_ks,
        "max_k_evaluated": max(evaluated_ks),
        "subsets_evaluated": subsets_evaluated,
        "total_possible_subsets": (2**p) - 1,
        "note": (
            f"因編碼後特徵數為 {p}（總子集合數 {(2**p) - 1:,}），依設定檔上限僅窮舉至 k = {max(evaluated_ks)}（共評估 {subsets_evaluated:,} 組），未以其他演算法暗中替代。"
            if capped
            else f"已完整窮舉全部 {subsets_evaluated} 個非空特徵子集合（k = 1..{p}）。"
        ),
    }
    return best_subset, by_k, meta


def select_for_training_fold(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    cv_folds: int,
    random_state: int,
    fs_config: dict[str, Any],
) -> dict[str, Any]:
    """Run all 6 feature selection strategies strictly on a single training dataset."""
    p = X_tr.shape[1]
    all_idx = list(range(p))

    lasso_auto, lasso_rank = _rank_from_linear_cv("lasso", X_tr, y_tr, cv_folds, random_state)
    enet_auto, enet_rank = _rank_from_linear_cv("elasticnet", X_tr, y_tr, cv_folds, random_state)
    rfe_auto, rfe_by_k = _rfe_selection(X_tr, y_tr, cv_folds, random_state)
    sfs_auto, sfs_by_k = _sfs_selection(X_tr, y_tr, cv_folds, random_state)
    exh_auto, exh_by_k, exh_meta = _exhaustive_selection(
        X_tr,
        y_tr,
        cv_folds,
        random_state,
        full_feature_limit=int(fs_config.get("exhaustive_full_feature_limit", 10)),
        max_k_when_capped=int(fs_config.get("exhaustive_max_k_when_capped", 4)),
    )

    return {
        "baseline": {"auto": all_idx, "by_k": {p: all_idx}},
        "lasso": {
            "auto": lasso_auto,
            "by_k": {k: sorted(lasso_rank[:k]) for k in range(1, p + 1)},
        },
        "elasticnet": {
            "auto": enet_auto,
            "by_k": {k: sorted(enet_rank[:k]) for k in range(1, p + 1)},
        },
        "rfe": {"auto": rfe_auto, "by_k": rfe_by_k},
        "sfs": {"auto": sfs_auto, "by_k": sfs_by_k},
        "exhaustive": {"auto": exh_auto, "by_k": exh_by_k, "meta": exh_meta},
    }


def _eval_ols_fold(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    selected_cols: list[str],
) -> dict[str, float]:
    """Fit plain OLS on selected columns of fold-train and score fold-val."""
    ols = LinearRegression()
    ols.fit(X_tr[selected_cols], y_tr)
    preds = ols.predict(X_va[selected_cols])
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_va, preds))),
        "mae": float(mean_absolute_error(y_va, preds)),
        "r2": float(r2_score(y_va, preds)),
    }


def run_feature_selection_study(prepared: PreparedDataset) -> dict[str, Any]:
    """Execute leak-free nested 5-fold CV for all 6 methods and all k progressions.

    Every outer CV fold fits its own CategoricalEncoder, StandardScaler, and
    internal feature selection strictly on its training partition before scoring
    OLS on its validation partition. Final method subsets are refit on the full
    training split (X_train, y_train) without ever touching X_test during selection.
    """
    config = prepared.config
    split_cfg = config["split"]
    fs_cfg = config.get("feature_selection", {})
    cv_folds = int(split_cfg.get("cv_folds", 5))
    random_state = int(split_cfg.get("random_state", 42))

    feature_names = [spec.name for spec in prepared.encoded_specs]
    p = len(feature_names)

    # 1. Fit selectors on the complete training split to obtain canonical subsets.
    full_train_selections = select_for_training_fold(
        prepared.X_train, prepared.y_train, cv_folds, random_state, fs_cfg
    )

    # 2. Honest outer 5-fold CV: re-encode and re-select strictly inside every fold.
    outer_kf = _make_kf(cv_folds, random_state)
    method_ids = [spec["id"] for spec in ALGORITHM_SPECS]

    outer_auto_metrics: dict[str, list[dict[str, Any]]] = {mid: [] for mid in method_ids}
    outer_by_k_metrics: dict[str, dict[int, list[dict[str, float]]]] = {
        mid: {k: [] for k in full_train_selections[mid]["by_k"].keys()} for mid in method_ids
    }

    for fold_num, (tr_pos, va_pos) in enumerate(outer_kf.split(prepared.X_train_raw), start=1):
        fold_X_tr_raw = prepared.X_train_raw.iloc[tr_pos]
        fold_X_va_raw = prepared.X_train_raw.iloc[va_pos]
        fold_y_tr = prepared.y_train.iloc[tr_pos]
        fold_y_va = prepared.y_train.iloc[va_pos]

        fold_encoder = CategoricalEncoder(config)
        fold_X_tr = fold_encoder.fit_transform(fold_X_tr_raw)
        fold_X_va = fold_encoder.transform(fold_X_va_raw)
        fold_cols = list(fold_X_tr.columns)

        fold_sel = select_for_training_fold(fold_X_tr, fold_y_tr, cv_folds, random_state, fs_cfg)

        for mid in method_ids:
            auto_cols = [fold_cols[i] for i in fold_sel[mid]["auto"]]
            scores = _eval_ols_fold(fold_X_tr, fold_y_tr, fold_X_va, fold_y_va, auto_cols)
            outer_auto_metrics[mid].append(
                {
                    "fold": fold_num,
                    "selected_features": auto_cols,
                    "n_features": len(auto_cols),
                    **scores,
                }
            )

            for k, bucket in outer_by_k_metrics[mid].items():
                if k in fold_sel[mid]["by_k"]:
                    k_cols = [fold_cols[i] for i in fold_sel[mid]["by_k"][k]]
                    k_scores = _eval_ols_fold(fold_X_tr, fold_y_tr, fold_X_va, fold_y_va, k_cols)
                    bucket.append(k_scores)

    # 3. Aggregate method comparison summary and progression tables.
    method_comparisons: list[dict[str, Any]] = []
    progressions: dict[str, list[dict[str, Any]]] = {}

    for spec in ALGORITHM_SPECS:
        mid = spec["id"]
        auto_indices = sorted(full_train_selections[mid]["auto"])
        auto_names = [feature_names[i] for i in auto_indices]
        subset_key = "-".join(str(i) for i in auto_indices)

        fold_rows = outer_auto_metrics[mid]
        rmses = [r["rmse"] for r in fold_rows]
        maes = [r["mae"] for r in fold_rows]
        r2s = [r["r2"] for r in fold_rows]

        method_comparisons.append(
            {
                "id": mid,
                "name": spec["name"],
                "short_name": spec["short_name"],
                "category": spec["category"],
                "description": spec["description"],
                "n_features": len(auto_indices),
                "selected_indices": auto_indices,
                "selected_features": auto_names,
                "subset_key": subset_key,
                "outer_cv_rmse_mean": float(np.mean(rmses)),
                "outer_cv_rmse_std": float(np.std(rmses, ddof=1)),
                "outer_cv_mae_mean": float(np.mean(maes)),
                "outer_cv_r2_mean": float(np.mean(r2s)),
                "fold_details": fold_rows,
            }
        )

        prog_list: list[dict[str, Any]] = []
        for k in sorted(full_train_selections[mid]["by_k"].keys()):
            k_indices = sorted(full_train_selections[mid]["by_k"][k])
            k_names = [feature_names[i] for i in k_indices]
            k_key = "-".join(str(i) for i in k_indices)
            k_folds = outer_by_k_metrics[mid][k]
            prog_list.append(
                {
                    "k": k,
                    "selected_indices": k_indices,
                    "selected_features": k_names,
                    "subset_key": k_key,
                    "outer_cv_rmse": float(np.mean([r["rmse"] for r in k_folds])),
                    "outer_cv_rmse_std": float(np.std([r["rmse"] for r in k_folds], ddof=1)),
                    "outer_cv_r2": float(np.mean([r["r2"] for r in k_folds])),
                }
            )
        progressions[mid] = prog_list

    # 4. Select recommended method strictly by lowest outer CV RMSE
    #    (tie-break by fewer features for parsimony, then deterministic order).
    recommended_method = min(
        method_comparisons,
        key=lambda item: (round(item["outer_cv_rmse_mean"], 8), item["n_features"]),
    )

    return {
        "n_encoded_features": p,
        "feature_names": feature_names,
        "method_comparisons": method_comparisons,
        "progressions": progressions,
        "exhaustive_meta": full_train_selections["exhaustive"]["meta"],
        "recommended_method_id": recommended_method["id"],
        "recommended_subset_key": recommended_method["subset_key"],
    }
