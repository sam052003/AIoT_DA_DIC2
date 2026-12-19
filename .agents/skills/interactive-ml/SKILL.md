---
name: interactive-ml
description: >-
  Build a configuration-driven interactive Multiple Linear Regression dashboard
  for a new tabular dataset, including feature selection, model evaluation,
  statistical diagnostics, JSON export, and browser-side prediction.
---

# Interactive ML Dashboard Workflow (`interactive-ml`)

Use this skill to onboard a new tabular regression problem onto the shared
Static-First pipeline (`main.py`, `src/*.py`) and shared static dashboard
(`website/`) **without duplicating Python algorithms or frontend code**.

## Reused Shared Components (Do Not Duplicate)

- Python pipeline: `main.py`, `src/preprocessing.py`, `src/feature_selection.py`, `src/modeling.py`, `src/export_web_data.py`
- Static dashboard: `website/index.html`, `website/style.css`, `website/app.js`, `website/data/registry.json`
- Config template: [templates/problem_config.json](./templates/problem_config.json) (same schema as `configs/startups.json`)

---

## Execution Workflow

### Step 1 — Understand the New Problem

Before editing any file, inspect the dataset and record:

1. **Problem identity**: `problem_id` (URL-safe slug, e.g. `energy_efficiency`), `problem_number` (`problem_02`), display `title` and `subtitle` (Traditional Chinese with standard English ML terms).
2. **Dataset source & format**: source URL/citation and local file path under `data/` (`.csv`, `.xlsx`, or `.xls`).
3. **Target variable**: exact column name, Traditional Chinese label, and unit.
4. **Input features**:
   - **Numerical features**: exact column names, labels, short labels, units, slider step, and sensible default values.
   - **Categorical features**: exact column names, full list of known category values, display labels, and chosen `reference_category` (baseline level dropped during One-Hot Encoding).
5. **Excluded columns**: any secondary targets or ID/leakage columns (e.g. `Cooling Load (Y2)`) that must never enter model inputs.
6. **Known structural issues**: check encoded feature count `p` and potential exact collinearity / rank deficiency (e.g. linear identities among geometric features).

### Step 2 — Prepare the Dataset and Configuration

1. Place the validated raw dataset file in `data/<dataset_file>`. Confirm column names match the config and check for missing values (the pipeline fails fast on missing values).
2. Copy [templates/problem_config.json](./templates/problem_config.json) to `configs/<problem_id>.json` and replace every `<PLACEHOLDER>` with real values.
3. **Categorical encoding rules (strict anti-leakage & fold stability)**:
   - Always declare the full known `categories` list and explicit `reference_category` in `configs/<problem_id>.json`.
   - `CategoricalEncoder` preserves the exact declared column names, order, and indices across every CV training fold—even when a fold happens to lack one or more categories.
   - Never infer categories or scaling parameters from validation or test splits.
   - Any unseen category encountered at `transform()` time maps to all-zero dummy columns (never creating new columns or throwing index errors).

#### Required Configuration Fields (`configs/<problem_id>.json`)

| Field | Purpose |
| :--- | :--- |
| `problem_id`, `problem_number`, `title`, `subtitle`, `description` | Problem identifier, registry key, and dashboard overview metadata |
| `data_path`, `data_source_label`, `data_source_url` | Local dataset path (relative to repo root) and source attribution |
| `target` (`column`, `label`, `unit`) | Continuous regression target definition |
| `exclude_columns` | Columns explicitly forbidden from appearing in model inputs |
| `numerical_features[]` | `column`, `label`, `short_label`, `unit`, `step`, `default_value` (optional `slider_min`, `slider_max`) |
| `categorical_features[]` | `column`, `label`, `short_label`, `reference_category`, `categories[{value, label}]` |
| `split` | `test_size` (`0.2`), `random_state` (`42`), `cv_folds` (`5`) |
| `feature_selection` | `exhaustive_full_feature_limit` (`10`), `exhaustive_max_k_when_capped` (`4`), `manual_subset_feature_limit` (`8`) |
| `output` | `results_dir`, `web_data_path`, `registry_path` (`website/data/registry.json`) |
| `limitations[]` | Dataset-specific modeling and statistical disclaimers shown in Methodology |

### Step 3 — Execute the Existing ML Pipeline

Run the shared CLI entrypoint with the new config:

```bash
python main.py --config configs/<problem_id>.json
```

This single command preserves the full methodology without code duplication:

- Fixed **80/20 train/test split** with `random_state = 42`.
- Training-only **Nested / Outer 5-fold CV** where every outer fold fits its own `CategoricalEncoder`, `StandardScaler`, and internal hyperparameter/feature selection strictly on its training partition.
- Six method groups: **Baseline (All Features)**, **Lasso (L1)**, **ElasticNet (L1 + L2)**, **RFE**, **SFS**, and **Exhaustive Feature Selection**.
- Recommended subset chosen strictly by lowest **Nested / Outer 5-fold CV RMSE** (tie-broken by fewer features); test metrics are never used for model selection.
- Final OLS refit on the complete training split (`statsmodels.OLS`) reporting genuine **RMSE**, **MAE**, **R²**, Adjusted R², coefficients, SE, `t`, `p-value`, 95% CI, **VIF**, residuals, and **95% prediction interval** parameters where valid.
- Automatic rank-deficiency detection (`matrix_rank < n_cols`): invalid `VIF`, `p-value`, `CI`, and `95% PI` are exported as `null` (strict JSON with `allow_nan=False`) and surfaced with a clear warning banner in the UI.
- Never fabricate metrics, equations, or unavailable subsets.

### Step 4 — Handle Larger Feature Spaces

Let `p` be the total number of encoded features (numerical + dummy columns):

- **Exhaustive Feature Selection limit** (`exhaustive_full_feature_limit = 10`, `exhaustive_max_k_when_capped = 4`):
  - When `p <= 10` (e.g. 50 Startups, `p = 5`, 31 subsets): evaluates all `2^p - 1` non-empty subsets (`k = 1..p`).
  - When `p > 10` (e.g. Energy Efficiency, `p = 14`, 16,383 possible subsets): evaluates all subsets up to `k <= exhaustive_max_k_when_capped` (e.g. `k = 1..4`, 1,470 subsets). `capabilities.exhaustive_meta` records `capped: true`, `evaluated_ks`, `subsets_evaluated`, and an explanatory Traditional Chinese `note`.
  - **Never** claim every subset was evaluated when capped, and **never** silently substitute SFS or another heuristic for Exhaustive Search.
- **Manual subset selection limit** (`manual_subset_feature_limit = 8`):
  - When `p <= 8`: exports all `2^p - 1` subsets (`manual_subset_supported: true`) and enables arbitrary checkbox toggling in the browser.
  - When `p > 8`: exports only the precomputed subsets produced by the 6 methods and their `k`-progressions (`manual_subset_supported: false`), disables arbitrary checkbox toggling in the UI, and informs users that uncomputed combinations are never simulated or fabricated.

### Step 5 — Export Website Data

`main.py` automatically invokes `src/export_web_data.py` to generate:

1. `website/data/<problem_id>.json` — strict JSON containing `meta`, `capabilities`, `encoded_features`, `input_controls`, `recommended`, `methods`, `progressions`, and `models` (coefficients, diagnostics, test points, and browser prediction/PI parameters).
2. `website/data/registry.json` — automatically upserts the new problem entry **without removing existing problems**.
3. `results/<problem_number>/` — `feature_selection_comparison.csv`, `all_subsets_metrics.csv`, and `evaluation_summary.json`.

### Step 6 — Integrate with the Shared Website

Do **not** create a separate HTML/CSS/JS app for the new dataset. The shared dashboard (`website/index.html`, `website/style.css`, `website/app.js`) dynamically reads `website/data/registry.json` and loads `website/data/<problem_id>.json` to render:

- Problem Switcher (switching seamlessly between registered problems)
- Overview (dataset summary, split, target, CV-recommended KPIs)
- Feature Selection (6 methods + Compare All, `k` slider respecting exhaustive cap, manual checkboxes when supported, Chart.js Nested CV RMSE/R² charts, method comparison table)
- Model Analysis (dynamic OLS equation, coefficient & VIF table with rank-deficiency notice when applicable, Actual vs. Predicted and Residuals plots)
- Interactive Prediction (numerical sliders, categorical dropdowns, real-time browser-side prediction + 95% PI when valid, extrapolation warning, Reset)
- Methodology (CRISP-DM, algorithms, Nested vs. Fixed-Subset CV distinction, source & limitations)

Only modify shared frontend code if a genuine formatting/UX bug affects multi-dataset reuse; never hardcode dataset names, feature counts, feature labels, or target units.

### Step 7 — Verify the Results

Run and record every check before finalizing:

1. **Dataset & Config Validity**: Confirm row count, train/test sizes, zero missing values, and excluded columns are absent from `encoded_features`.
2. **No Data Leakage**: Run `python -m pytest -v` to confirm test-set perturbation tests and fold-specific encoding pass.
3. **Stable Categorical Encoding**: Confirm missing-category CV fold tests pass and encoded column order matches config.
4. **Strict JSON Integrity**: Verify `website/data/<problem_id>.json` and `results/<problem_number>/evaluation_summary.json` parse strictly with no `NaN` or `Infinity`.
5. **Model & Equation Consistency**: Verify `recommended.subset_key` matches lowest Nested/Outer CV RMSE and equations match exported coefficients.
6. **Python / JavaScript Prediction Consistency**: Verify `website/app.js::computePrediction()` matches `src/modeling.py::predict_from_exported_model()` and `statsmodels.OLS.get_prediction()` (both mean and 95% PI where valid) within `1e-6`.
7. **Browser & Responsive Verification**: Start a local static server (`python -m http.server 8765 --bind 127.0.0.1 --directory website`) and verify in Chrome:
   - Zero console/network errors.
   - Problem switcher loads the dataset cleanly.
   - Algorithm tabs, `k` slider, manual checkboxes (or disabled notice when `p > 8`), charts, equation, prediction, and Reset all work accurately.
   - Desktop and mobile (`390px`) layouts have no horizontal overflow (`scrollWidth <= innerWidth`).
8. **Computational Limits & Collinearity Transparency**: Verify capped exhaustive search notes and rank-deficient `null` diagnostics render accurately without fabricating values.
9. **Record Execution Evidence**: Log the actual Skill invocation, commands, outputs, and verification results in `docs/skill_execution.md`.
