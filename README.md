# Interactive Machine Learning Lab（AIoT-DA DIC2）

研究所 **AIoT Data Analytics（DIC2）** 課堂專題：以輕量級 **Static-First** 架構打造多元線性迴歸與特徵選擇互動式網站，並透過 **Antigravity Workspace Skill** 展示跨資料集分析流程的實際重用。

> **目前進度**：`W3 — Problem 2（Building Energy Efficiency）Skill 重用實作完成`（已直接透過 Antigravity Workspace Skill `interactive-ml` 完成 Problem 2 分析並整合至共用雙題目互動網站，待審查後進入 W4 GitHub Pages 部署與最終繳交）。

---

## 1. 專案目標與題目規劃

本專題包含兩個多元線性迴歸（Multiple Linear Regression）題目，共用同一套設定檔驅動的 Python 分析管線與互動式靜態網頁：

| 題目 | 資料集 | 預測目標 | 特徵與編碼概要 | 狀態與角色 |
| :--- | :--- | :--- | :--- | :--- |
| **Problem 1** | [50 Startups](https://gist.githubusercontent.com/GaneshSparkz/b5662effbdae8746f7f7d8ed70c42b2d/raw/faf8b1a0d58e251f48a647d3881e7a960c3f0925/50_Startups.csv) | `Profit` | 3 數值特徵 + `State` One-Hot（`California` 基準）→ **5 個編碼特徵**（31 個非空子集合） | **W1 已完成**：建立標準管線與共用互動式網站 |
| **Problem 2**（暫定最終繳交主題） | [UCI Energy Efficiency (#242)](https://archive.ics.uci.edu/dataset/242/energy+efficiency) | `Heating Load (Y1)`（排除 `Cooling Load (Y2)`） | 6 數值特徵 + `Orientation`、`Glazing Area Distribution` One-Hot → **14 個編碼特徵** | **W3 已完成**：直接呼叫 `interactive-ml` Skill 完成分析並整合至共用網站 |

---

## 2. Problem 1（50 Startups）實際評估結果

固定 `random_state = 42`、80/20 切分（訓練 40 筆 / 保留測試 10 筆），所有前處理與特徵選擇均嚴格於外層訓練折內執行（防資料洩漏之 **Nested / Outer 5-fold CV**），並以 **Nested / Outer 5-fold CV RMSE** 挑選推薦方法：

| 方法 | 特徵數 | 完整訓練集入選特徵 | Nested / Outer 5-fold CV RMSE (± SD) | 測試集 RMSE | 測試集 MAE | 測試集 R² |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Lasso (L1)**（CV 推薦） | 3 | `R&D Spend`, `Administration`, `Marketing Spend` | **9,495.81 ± 3,174.76** | **8,995.91** | 6,979.15 | **0.9001** |
| **RFE** | 3 | `R&D Spend`, `Administration`, `Marketing Spend` | 9,519.09 ± 3,470.16 | 8,995.91 | 6,979.15 | 0.9001 |
| **SFS** | 3 | `R&D Spend`, `Administration`, `Marketing Spend` | 9,532.69 ± 3,273.92 | 8,995.91 | 6,979.15 | 0.9001 |
| **Exhaustive**（全 31 組） | 3 | `R&D Spend`, `Administration`, `Marketing Spend` | 9,532.69 ± 3,273.92 | 8,995.91 | 6,979.15 | 0.9001 |
| **Baseline (All Features)** | 5 | 全 5 個編碼特徵（含 `State_Florida`, `State_New York`） | 9,550.68 ± 3,282.68 | 9,055.96 | 6,961.48 | 0.8987 |
| **ElasticNet (L1 + L2)** | 5 | 全 5 個編碼特徵 | 9,550.68 ± 3,282.68 | 9,055.96 | 6,961.48 | 0.8987 |

> **CV 指標區分說明**：
> - **Nested / Outer 5-fold CV（上表與網站比較折線圖）**：在每一外層訓練折內重新執行編碼、標準化與特徵選擇（含內部超參數調校），評估的是整個「特徵選擇＋OLS 建模」流程的無洩漏泛化誤差，並作為推薦模型的挑選依據（Lasso 為 `9,495.81 ± 3,174.76`）。
> - **Fixed-Subset 5-fold CV（網站單一模型列與模型分析區）**：針對單一已固定之特徵子集合僅重訓 OLS（不重跑特徵選擇）的訓練集 5-fold CV 分數；例如上述 3 特徵組合之 Fixed-Subset CV RMSE 為 `9,104.68 ± 3,345.09`。兩者評估定義不同，數值無須相等。

推薦子集合於完整訓練集（40 筆）重新擬合之 OLS 迴歸方程式：

```text
Profit = 54,071.8757 + 0.8038 × R&D Spend - 0.0679 × Administration + 0.0312 × Marketing Spend
```

---

## 2.5 Problem 2（Building Energy Efficiency）實際評估結果（透過 `interactive-ml` Skill 重用）

固定 `random_state = 42`、80/20 切分（訓練 614 筆 / 保留測試 154 筆），明確排除 `Cooling Load (Y2)`，以 14 個編碼後特徵預測 `Heating Load (Y1)`（單位：`kWh/m²`）：

| 方法 | 特徵數 | Nested / Outer 5-fold CV RMSE (± SD) | 測試集 RMSE | 測試集 MAE | 測試集 R² | 備註 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **RFE**（CV 推薦） | 10 | **2.8178 ± 0.1376** | **2.8638** | **2.0513** | **0.9213** | 排除 `Wall Area` 與 `Orientation`，Full-rank |
| **SFS** | 10 | 2.8223 ± 0.1341 | 2.8638 | 2.0513 | 0.9213 | 排除 `Roof Area` 與 `Orientation`，Full-rank |
| **Baseline (All Features)** | 14 | 2.8285 ± 0.1381 | 2.8723 | 2.0590 | 0.9209 | 含完全共線性（Rank-deficient；VIF/p/PI 為 `null`） |
| **Lasso (L1)** | 12 | 2.8315 ± 0.1330 | 2.8724 | 2.0587 | 0.9208 | 排除 `Wall Area` 與 `Orientation_4`，Full-rank |
| **ElasticNet (L1 + L2)** | 12 | 2.8341 ± 0.1348 | 2.8724 | 2.0587 | 0.9208 | 同 Lasso 12 特徵，Full-rank |
| **Exhaustive**（上限 `k <= 4`） | 4 | 2.9351 ± 0.1669 | 3.0514 | 2.1853 | 0.9107 | 上限內最佳：`Relative Compactness`, `Roof Area`, `Overall Height`, `Glazing Area` |

> **大特徵空間計算上限與共線性說明**：
> - **Exhaustive Search 上限**：14 個特徵共有 `16,383` 個非空子集合，依設定檔上限（`exhaustive_max_k_when_capped = 4`）僅窮舉 `k = 1..4` 共 **1,470 個不重複候選子集合**（跨外層 5-fold CV 與完整訓練集共 44,100 次內部 OLS 擬合，總執行時間 `14.19s`），不暗中以其他演算法替代；前端亦停用任意手動子集合勾選，僅切換已預計算之 30 組模型。
> - **完全共線性（Rank Deficiency）**：全部 768 筆資料精確滿足 `Surface Area = Wall Area + 2 × Roof Area`（最大誤差 `0.0`）；同時納入三者之模型（含 Baseline）自動輸出 `null` 診斷並於網站提示，不偽造推論統計量。

---

## 3. 本機執行與預覽方式

### 1. 安裝相依套件
```powershell
pip install -r requirements.txt
```

### 2. 執行分析與模型匯出（共用管線，設定檔驅動）
```powershell
# Problem 1 — 50 Startups
python main.py --config configs/startups.json

# Problem 2 — Building Energy Efficiency（透過 interactive-ml Skill 重用）
python main.py --config configs/energy_efficiency.json
```
上述指令將分別產出 `results/problem_01/`、`results/problem_02/` 與 `website/data/*.json`，並自動更新 `website/data/registry.json`。

### 3. 執行自動化測試（防洩漏、JSON 完整性、Python/JS 預測一致性）
```powershell
python -m pytest -v
```

### 4. 本機啟動靜態互動網站
```powershell
python -m http.server 8765 --bind 127.0.0.1 --directory website
```
開啟瀏覽器前往 `http://127.0.0.1:8765/` 即可體驗互動儀表板（瀏覽器端僅執行離線模型係數推論，不需後端 API）。

---

## 4. 技術架構與目錄結構

採用無後端伺服器的 **Static-First** 架構（`Python → JSON → HTML / CSS / Vanilla JS + Chart.js`）。詳細設計請參閱 [MyPlan/design.md](MyPlan/design.md)，協作與防洩漏守則請參閱 [AGENTS.md](AGENTS.md)。

```text
AIoT_DA_DIC2/
├── .agents/skills/interactive-ml/
│   ├── SKILL.md                        # W2 萃取之可重用 Workspace Skill
│   └── templates/problem_config.json   # 新題目 JSON 設定檔範本
├── MyPlan/design.md                    # 專案規劃與技術設計文件
├── configs/
│   ├── startups.json                   # Problem 1 設定檔
│   └── energy_efficiency.json          # Problem 2 設定檔（由 Skill 範本建立）
├── data/
│   ├── 50_Startups.csv                 # Problem 1 原始資料集
│   └── energy_efficiency.csv           # Problem 2 驗證後資料集（源自 UCI #242）
├── docs/skill_execution.md             # Skill 驗證（W2）與 Problem 2 重用（W3）實證紀錄
├── src/
│   ├── preprocessing.py                # 資料驗證、80/20 切分與訓練集專用編碼器
│   ├── feature_selection.py            # 六種特徵選擇策略與防洩漏外層 5-fold CV
│   ├── modeling.py                     # Statsmodels OLS 擬合、VIF/p-value 與 95% PI 參數
│   └── export_web_data.py              # 嚴格 JSON 匯出與 results/ 報表輸出
├── website/
│   ├── index.html                      # 共用單頁式繁體中文互動儀表板（雙題目切換）
│   ├── style.css                       # 桌面與行動裝置響應式樣式
│   ├── app.js                          # 動態渲染、Chart.js 圖表、約束提醒與瀏覽器端推論
│   └── data/                           # registry.json、startups.json、energy_efficiency.json
├── results/
│   ├── problem_01/                     # Problem 1 CSV / JSON 實際評估結果
│   └── problem_02/                     # Problem 2 CSV / JSON 實際評估結果
├── tests/
│   ├── test_pipeline.py                # Problem 1 防洩漏、JSON 完整性與 Py/JS 一致性測試
│   └── test_energy_efficiency.py       # Problem 2 計算上限、降秩與 Py/JS 一致性測試
├── main.py                             # 設定檔驅動之主執行入口
├── requirements.txt
├── AGENTS.md
├── .gitignore
└── README.md
```

### 4.1 可重用 Antigravity Workspace Skill（W2）

已將 Problem 1 的設定檔驅動分析與靜態網站資料匯出流程萃取為 Workspace Skill：

- **Skill 主檔**：[.agents/skills/interactive-ml/SKILL.md](.agents/skills/interactive-ml/SKILL.md)
- **設定檔範本**：[.agents/skills/interactive-ml/templates/problem_config.json](.agents/skills/interactive-ml/templates/problem_config.json)
- **驗證與執行紀錄**：[docs/skill_execution.md](docs/skill_execution.md)（包含 W2 Problem 1 重現驗證與 W3 Problem 2 實際自動探索呼叫與重用證據）

---

## 5. 開發里程碑（Roadmap）

- [x] **W0 — Initialization & Planning**：檢視參考專案、初始化儲存庫、撰寫規劃與協作規範文件。
- [x] **W1 — Problem 1 Implementation**：實作 50 Startups 分析管線、比較六種特徵選擇方法、建置共用互動網站並完成自動化與瀏覽器驗證。
- [x] **W2 — Skill Extraction**：將分析與網站資料匯出流程萃取為 `.agents/skills/interactive-ml/SKILL.md` 與設定檔範本，並以 Problem 1 完成重現驗證。
- [x] **W3 — Problem 2 Implementation**：直接透過 Antigravity Workspace Skill `interactive-ml` 完成 Building Energy Efficiency 分析、整合至共用雙題目網站並於 `docs/skill_execution.md` 紀錄重用證據。
- [ ] **W4 — Deployment & Submission**：部署 GitHub Pages、雙題目驗證與截圖、完成最終 README 與公開網址確認。

---

## 6. 參考專案

本專案以以下兩個課堂專案作為功能範疇與呈現方式的參考，並獨立實作：
- Reference A: [huanchen1107/AIoT-DIC2-MultipleLR](https://github.com/huanchen1107/AIoT-DIC2-MultipleLR)（[Demo](https://huanchen1107.github.io/AIoT-DIC2-MultipleLR/)）
- Reference B: [bogerneal/1014](https://github.com/bogerneal/1014)（[Demo](https://bogerneal.github.io/1014/#methodology)）
