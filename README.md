# Interactive Machine Learning Lab（AIoT-DA DIC2）

研究所 **AIoT Data Analytics（DIC2）** 課堂專題：以輕量級 **Static-First** 架構打造多元線性迴歸與特徵選擇互動式網站，並透過 **Antigravity Workspace Skill** 展示跨資料集分析流程的實際重用。

> **目前進度**：`W0 — 專案初始化與架構規劃`（已完成參考專案研究、儲存庫初始化與設計文件，待審查後進入 W1 實作）。

---

## 1. 專案目標與題目規劃

本專題包含兩個多元線性迴歸（Multiple Linear Regression）題目，共用同一套設定檔驅動的 Python 分析管線與互動式靜態網頁：

| 題目 | 資料集 | 預測目標 | 特徵與編碼概要 | 專題角色 |
| :--- | :--- | :--- | :--- | :--- |
| **Problem 1** | [50 Startups](https://gist.githubusercontent.com/GaneshSparkz/b5662effbdae8746f7f7d8ed70c42b2d/raw/faf8b1a0d58e251f48a647d3881e7a960c3f0925/50_Startups.csv) | `Profit` | 3 數值特徵 + `State` One-Hot（`California` 基準）→ **5 個編碼特徵** | 建立標準分析流程與共用互動式網站，並萃取出可重用 Skill |
| **Problem 2**（暫定最終繳交主題） | [UCI Energy Efficiency (#242)](https://archive.ics.uci.edu/dataset/242/energy+efficiency) | `Heating Load (Y1)`（排除 `Cooling Load (Y2)`） | 6 數值特徵 + `Orientation`、`Glazing Area Distribution` One-Hot → **14 個編碼特徵** | 直接呼叫 W2 萃取的 Workspace Skill 執行分析並整合至共用網站 |

---

## 2. 技術架構（Static-First）

採用無後端伺服器的輕量級靜態架構：

- **離線分析與建模（Python）**：`Pandas`、`NumPy`、`Scikit-learn`、`Statsmodels`
  - 依精簡 **CRISP-DM** 流程執行 80/20 切分（`random_state = 42`）與訓練集 5-fold CV。
  - 比較 **Baseline（全特徵）**、**Lasso**、**ElasticNet**、**RFE**、**SFS**、**Exhaustive Feature Selection**（大特徵空間採明確記錄之組合上限）。
  - 將訓練完成之 OLS 模型係數、評估指標（RMSE / MAE / R²）、診斷統計（VIF / p-value / 殘差）與 95% 預測區間參數匯出為 JSON。
- **互動式前端（純靜態網頁）**：`HTML`、`CSS`、`Vanilla JavaScript`、`Chart.js`
  - 提供雙題目切換、演算法與特徵數 `k` 比較圖表、動態迴歸方程式、係數診斷表、殘差圖與即時瀏覽器端推論。
- **自動化部署**：`GitHub Actions` + `GitHub Pages`。

詳細設計規格請參閱 [MyPlan/design.md](MyPlan/design.md)，Agent 協作與開發守則請參閱 [AGENTS.md](AGENTS.md)。

---

## 3. 預計目錄結構

```text
AIoT_DA_DIC2/
├── .agents/skills/interactive-ml/SKILL.md   # W2 萃取之可重用 Workspace Skill
├── .github/workflows/pages.yml              # W4 GitHub Pages 自動部署流程
├── MyPlan/design.md                         # 專案規劃與技術設計文件
├── configs/                                 # 各題目獨立設定檔（startups.json / energy_efficiency.json）
├── data/                                    # 原始資料集
├── src/                                     # 共用 Python 前處理、特徵選擇、建模與 JSON 匯出模組
├── website/                                 # 共用單頁式互動儀表板（HTML / CSS / JS / data）
├── results/                                 # 實際執行之分析輸出（problem_01 / problem_02）
├── docs/skill_execution.md                  # W3 Skill 呼叫與執行實證紀錄
├── assets/screenshots/                      # W4 實機網站截圖
├── main.py                                  # 設定檔驅動之主執行入口
├── requirements.txt
├── AGENTS.md
├── .gitignore
└── README.md
```

---

## 4. 開發里程碑（Roadmap）

- [x] **W0 — Initialization & Planning**：檢視參考專案、初始化儲存庫、撰寫規劃與協作規範文件。
- [ ] **W1 — Problem 1 Implementation**：實作 50 Startups 分析管線、比較特徵選擇方法、建置共用互動網站並驗證。
- [ ] **W2 — Skill Extraction**：將分析與網站資料匯出流程萃取為 `.agents/skills/interactive-ml/SKILL.md`。
- [ ] **W3 — Problem 2 Implementation**：直接呼叫 Skill 完成 Building Energy Efficiency 分析、整合至共用網站並紀錄重用證據。
- [ ] **W4 — Deployment & Submission**：部署 GitHub Pages、雙題目驗證與截圖、完成最終 README 與公開網址確認。

---

## 5. 參考專案

本專案以以下兩個課堂專案作為功能範疇與呈現方式的參考，並獨立實作：
- Reference A: [huanchen1107/AIoT-DIC2-MultipleLR](https://github.com/huanchen1107/AIoT-DIC2-MultipleLR)（[Demo](https://huanchen1107.github.io/AIoT-DIC2-MultipleLR/)）
- Reference B: [bogerneal/1014](https://github.com/bogerneal/1014)（[Demo](https://bogerneal.github.io/1014/#methodology)）
