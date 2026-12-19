# AGENTS.md — AIoT-DA DIC2 Collaboration & Implementation Rules

## 1. Project Context & Scope

- **Project**: Interactive Machine Learning Lab (Graduate AIoT Data Analytics — DIC2)
- **Repository**: `https://github.com/sam052003/AIoT_DA_DIC2` (default branch: `main`)
- **Collaboration Model**:
  - **ChatGPT**: Planning, architecture review, milestone review, and GitHub PR review.
  - **Antigravity**: Implementation, execution, verification, documentation, and deployment.
  - **User**: Milestone approval and final submission.
- **Scope Discipline**: This is a lightweight in-class DIC assignment, not a production platform or full research suite. Keep code, architecture, and documentation simple, practical, and directly aligned with the assignment requirements.

## 2. Technical Constraints (Static-First)

- **Allowed Stack**: Python (`pandas`, `numpy`, `scikit-learn`, `statsmodels`), HTML, CSS, Vanilla JavaScript, Chart.js (or Plotly.js), JSON model artifacts, GitHub Actions, GitHub Pages.
- **Disallowed**: React, Next.js, Flask, FastAPI, backend APIs, databases, authentication, paid APIs, or heavy build toolchains.
- **Execution Boundary**:
  - Python performs all data preprocessing, feature selection, model training, cross-validation, statistical diagnostics, and JSON export offline.
  - The browser loads exported JSON and performs **client-side inference only** (linear prediction and 95% prediction interval from exported OLS parameters). Clearly distinguish browser-side inference from offline model training.
- **Website Language**: Traditional Chinese (`zh-TW`), retaining standard English ML terminology (`RMSE`, `MAE`, `R²`, `VIF`, `OLS`, `Lasso`, `ElasticNet`, `RFE`, `SFS`, `CV`, `CRISP-DM`).

## 3. Machine Learning & Statistical Rigor

- Use a fixed reproducible seed (`random_state = 42`), an **80/20 train/test split**, and **5-fold cross-validation** on the training set only.
- **No Data Leakage**: Fit all scalers, encoders, and feature selectors strictly on training data. Never use test-set scores to select models or feature subsets; select the recommended model strictly by **training CV RMSE**.
- **No Fabricated Values**: Never simulate unavailable model subsets or fabricate metrics, p-values, VIFs, or prediction intervals.
- **Exhaustive Feature Selection**:
  - Evaluate all non-empty subsets when the encoded feature count $p$ is small (e.g., $p \le 10$).
  - For larger encoded spaces (e.g., Problem 2 with $p = 14$), apply an explicit documented computational cap (e.g., `exhaustive_max_k = 4`) and surface the cap transparently in results and UI. Never silently substitute another algorithm.
- **Rank Deficiency & Multicollinearity**: Detect singular/rank-deficient design matrices (such as `Surface Area = Wall Area + 2 * Roof Area` in Building Energy Efficiency). Export invalid `VIF`, `p-value`, or `95% PI` values as `null` (never `NaN`/`Infinity` in JSON) and display clear explanatory notes in the UI.
- **Independent Implementation**: Use reference projects only for scope and UX benchmarking; do not copy classmates' code or visual design.

## 4. Config-Driven Reuse & Workspace Skill

- **Workspace Skill Path**: `.agents/skills/interactive-ml/SKILL.md` (verified against Antigravity's workspace customization discovery rules; must include YAML frontmatter with `name` and `description`).
- **No Code Duplication**: Both Problem 1 (`50 Startups`) and Problem 2 (`Building Energy Efficiency`) must share the same Python pipeline (`src/`, `main.py`) and static frontend (`website/`), parameterized via JSON config files in `configs/`.
- **Evidence**: Record actual Skill invocation and execution results for Problem 2 in `docs/skill_execution.md`.

## 5. Git & Milestone Workflow

- Work on one milestone at a time (`W0` → `W1` → `W2` → `W3` → `W4`) on a dedicated feature branch (e.g., `feat/w0-project-foundation`).
- Open a Pull Request targeting `main` at the end of each milestone.
- **Do not** auto-merge PRs and **do not** start the next milestone until review and approval are completed.
