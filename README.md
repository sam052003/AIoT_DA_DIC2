# Interactive Machine Learning Lab（AIoT-DA DIC2）

**Live Demo**：https://sam052003.github.io/AIoT_DA_DIC2/

[![Interactive Machine Learning Lab Live Demo](docs/screenshots/live-demo-banner.jpg)](https://sam052003.github.io/AIoT_DA_DIC2/)

研究所 **AIoT Data Analytics（DIC2）** 課堂專題：以輕量級 **Static-First** 架構打造多元線性迴歸（Multiple Linear Regression）與特徵選擇互動式儀表板，並透過 **Antigravity Workspace Skill** 實際展示跨資料集分析管線與前端網站的直接重用。

- **公開展示網址（GitHub Pages Live Demo）**：https://sam052003.github.io/AIoT_DA_DIC2/（**已上線驗證通過**，驗證日期 `2026-12-20`，[Deployment Run #2](https://github.com/sam052003/AIoT_DA_DIC2/actions/runs/50515791968)）
- **GitHub 儲存庫**：https://github.com/sam052003/AIoT_DA_DIC2
- **建議最終繳交主題**：**Problem 2 — Building Energy Efficiency（建築物能源效率與供暖負載預測）**（詳細繳交摘要見 [docs/submission.md](docs/submission.md)）
- **目前進度**：`W0–W4 全部完成`（GitHub Pages 線上公開網站已通過雙題目桌面與手機實機瀏覽器驗證；作業繳交狀態維持待學生於課程平台正式提交）。

---

## 1. 專題目標與雙題目定義

本專題包含兩個多元線性迴歸問題，共用同一套設定檔驅動的 Python 分析管線與靜態互動網頁，不重複撰寫演算法或建立第二份網站：

| 題目 | 資料集與來源 | 預測目標 | 原始 → 編碼特徵 | 專題角色 |
| :--- | :--- | :--- | :--- | :--- |
| **Problem 1** | [50 Startups](https://gist.githubusercontent.com/GaneshSparkz/b5662effbdae8746f7f7d8ed70c42b2d/raw/faf8b1a0d58e251f48a647d3881e7a960c3f0925/50_Startups.csv)（50 筆） | `Profit`（USD） | 4 原始（3 數值 + `State`）→ **5 編碼特徵**（`California` 基準，31 組非空子集合） | 建立可重用 ML 管線與互動網站原型（W1），並萃取出 Workspace Skill（W2） |
| **Problem 2**（建議最終繳交主題） | [UCI Energy Efficiency #242](https://archive.ics.uci.edu/dataset/242/energy+efficiency)（768 筆，Tsanas & Xifara, 2012, DOI `10.24432/C51307`） | `Heating Load (Y1)`（`kWh/m²`，排除 `Cooling Load (Y2)`） | 8 原始（6 數值 + `Orientation`, `Glazing Area Distribution`）→ **14 編碼特徵**（理論 16,383 組） | 於新會話直接呼叫 `interactive-ml` Skill 完成分析並整合至共用網站（W3） |

> **單位說明**：UCI #242 原始檔案中繼資料未填寫 `units` 欄位；依原論文 Tsanas & Xifara (*Energy and Buildings*, 2012) 定義，供暖負載 `Heating Load (Y1)` 之單位為 `kWh/m²`（每平方公尺樓地板面積之熱負荷）。

---

## 2. 互動網站功能與實機預覽

共用單頁式響應式網站（`website/`）支援桌面與行動裝置，透過頂部題目切換器在 Problem 1 與 Problem 2 之間即時切換，包含五大模組：

- **總覽（Overview）**：資料集筆數、80/20 切分、輸入與目標定義、訓練集 Nested CV 推薦模型 KPI 卡片。
- **特徵選擇（Feature Selection）**：六組方法切換（Baseline、Lasso、ElasticNet、RFE、SFS、Exhaustive）與「全部演算法比較」、特徵數滑桿 `k`、Problem 1 全 31 組手動特徵勾選（Problem 2 停用並說明原因）、Chart.js 繪製之 RMSE vs. `k` 與 R² vs. `k` 折線圖、以及 Nested / Outer CV 方法比較表。
- **模型分析（Model Analysis）**：動態 OLS 迴歸方程式、Statsmodels 係數與共線性診斷表（$\beta$、SE、t、p 值、95% CI、VIF；降秩模型安全顯示 `不可計算` 與警告橫幅）、測試集 Actual vs. Predicted 與殘差分布圖。
- **互動式預測（Interactive Prediction）**：數值輸入與同步滑桿、類別下拉選單、瀏覽器端即時推論（使用 Python 離線匯出之 OLS 係數與共變異數矩陣）、95% 預測區間（有效時）、外推與物理約束提醒、一鍵重設。
- **方法說明（Methodology）**：精簡 CRISP-DM 六階段、六種特徵選擇演算法簡介、防資料洩漏與 CV 定義說明、資料來源與模型限制。

### 實機網站截圖預覽（於本機模擬 `/AIoT_DA_DIC2/` 子路徑實拍）

#### Problem 1 — 50 Startups 總覽與特徵選擇控制面板
![Problem 1 — 50 Startups Overview & Feature Selection](docs/screenshots/problem-01-startups.png)

#### Problem 2 — Building Energy Efficiency 總覽與模型比較
![Problem 2 — Building Energy Efficiency Overview](docs/screenshots/problem-02-energy-efficiency.png)

#### 互動式即時預測介面（Problem 2：即時點預測、95% 預測區間與係數拆解）
![Interactive Prediction Interface](docs/screenshots/interactive-prediction.png)

> 另有 390px 手機版響應式預覽截圖：[docs/screenshots/mobile-preview.png](docs/screenshots/mobile-preview.png)。上述功能皆已於 `2026-12-20` 直接針對線上公開網址 https://sam052003.github.io/AIoT_DA_DIC2/ 完成桌面與手機端實機瀏覽器驗證通過（HTTP 200、0 Console 錯誤、0 失敗網路請求）。

---

## 3. 實際模型評估結果

兩題均採一致且無資料洩漏之評估協定：固定 `random_state = 42`、**80/20 train/test split**、訓練集專用 **Nested / Outer 5-fold CV**（每一外層折內獨立執行類別編碼、標準化與內部特徵選擇／超參數調校），一律以 **Nested / Outer 5-fold CV RMSE** 挑選推薦方法（絕不以測試集選模），最後以完整訓練集重新擬合 OLS 模型並於保留測試集回報成效。

### 3.1 Problem 1 — 50 Startups（訓練 40 筆 / 保留測試 10 筆，5 編碼特徵）

| 方法 | 特徵數 | 完整訓練集入選特徵 | Nested / Outer 5-fold CV RMSE (± SD) | 測試集 RMSE | 測試集 MAE | 測試集 R² |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Lasso (L1)**（CV 推薦） | 3 | `R&D Spend`, `Administration`, `Marketing Spend` | **9,495.81 ± 3,174.76** | **8,995.91** | 6,979.15 | **0.9001** |
| **RFE** | 3 | `R&D Spend`, `Administration`, `Marketing Spend` | 9,519.09 ± 3,470.16 | 8,995.91 | 6,979.15 | 0.9001 |
| **SFS** | 3 | `R&D Spend`, `Administration`, `Marketing Spend` | 9,532.69 ± 3,273.92 | 8,995.91 | 6,979.15 | 0.9001 |
| **Exhaustive**（全 31 組） | 3 | `R&D Spend`, `Administration`, `Marketing Spend` | 9,532.69 ± 3,273.92 | 8,995.91 | 6,979.15 | 0.9001 |
| **Baseline (All Features)** | 5 | 全 5 個編碼特徵（含 `State_Florida`, `State_New York`） | 9,550.68 ± 3,282.68 | 9,055.96 | 6,961.48 | 0.8987 |
| **ElasticNet (L1 + L2)** | 5 | 全 5 個編碼特徵 | 9,550.68 ± 3,282.68 | 9,055.96 | 6,961.48 | 0.8987 |

- 推薦 3 特徵組合之 **Fixed-Subset 5-fold CV RMSE** 為 `9,104.68 ± 3,345.09`（固定特徵後僅重訓 OLS），與上表含每折重選之 **Nested / Outer 5-fold CV RMSE**（`9,495.81 ± 3,174.76`）定義不同，網站已明確標註區分。
- 完整訓練集 OLS 方程式：`Profit = 54,071.8757 + 0.8038 × R&D Spend - 0.0679 × Administration + 0.0312 × Marketing Spend`。

### 3.2 Problem 2 — Building Energy Efficiency（訓練 614 筆 / 保留測試 154 筆，14 編碼特徵）

| 方法 | 特徵數 | Nested / Outer 5-fold CV RMSE (± SD) | 測試集 RMSE | 測試集 MAE | 測試集 R² | 矩陣狀態與備註 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **RFE**（CV 推薦） | 10 | **2.8178 ± 0.1376** | **2.8638** | **2.0513** | **0.9213** | Full-rank（排除 `Wall Area` 與 `Orientation`，仍具高 VIF） |
| **SFS** | 10 | 2.8223 ± 0.1341 | 2.8638 | 2.0513 | 0.9213 | Full-rank（排除 `Roof Area` 與 `Orientation`） |
| **Baseline (All Features)** | 14 | 2.8285 ± 0.1381 | 2.8723 | 2.0590 | 0.9209 | **Rank-deficient**（VIF / p-value / 95% CI / 95% PI 輸出 `null`） |
| **Lasso (L1)** | 12 | 2.8315 ± 0.1330 | 2.8724 | 2.0587 | 0.9208 | Full-rank（排除 `Wall Area` 與 `Orientation_4`） |
| **ElasticNet (L1 + L2)** | 12 | 2.8341 ± 0.1348 | 2.8724 | 2.0587 | 0.9208 | Full-rank（同 Lasso 12 特徵） |
| **Exhaustive**（上限 `k <= 4`） | 4 | 2.9351 ± 0.1669 | 3.0514 | 2.1853 | 0.9107 | 上限內最佳：`Relative Compactness`, `Roof Area`, `Overall Height`, `Glazing Area` |

- **Exhaustive Search 計算上限**：14 個編碼特徵之理論非空子集合為 `16,383` 組；依設定上限（`exhaustive_max_k_when_capped = 4`）僅窮舉 `k = 1..4` 共 **1,470 個不重複候選子集合**（跨 1 次完整訓練集 + 5 個外層折 × 5 個內層折共 **44,100 次**內部 OLS 擬合，總執行時間 `14.19s`），絕不以啟發式演算法暗中替代；網頁端同時停用任意手動勾選，僅提供 30 組預計算模型。
- **降秩（Rank Deficiency）vs. 高度多重共線性**：實測全部 768 筆資料均精確滿足 `Surface Area = Wall Area + 2 × Roof Area`（最大誤差 `0.0`），同時納入三者之模型（含 Baseline）為降秩，無效統計量輸出為 `null`。推薦之 RFE（`k = 10`）雖排除 `Wall Area` 使矩陣恢復滿秩（可計算 VIF 與 95% PI），但**滿秩不代表消除所有多重共線性**—其中 `Relative Compactness`（VIF = `105.05`）、`Surface Area`（VIF = `112.37`）與 `Roof Area`（VIF = `32.11`）仍存在高度非完全多重共線性。

---

## 4. Antigravity Workspace Skill 萃取與直接重用

本專題的核心目標之一是展示 AI Agent 工作流程的實際重用，而非複製程式碼：

1. **W1（建立共用基礎）**：於 Problem 1 建立完全設定檔驅動的 Python 管線（`main.py`、`src/`）與共用前端（`website/`）。
2. **W2（Skill 萃取）**：將七步驟流程萃取為 Antigravity Workspace Skill [.agents/skills/interactive-ml/SKILL.md](.agents/skills/interactive-ml/SKILL.md) 與相容設定檔範本 [.agents/skills/interactive-ml/templates/problem_config.json](.agents/skills/interactive-ml/templates/problem_config.json)，並以 Problem 1 驗證逐位元重現。
3. **W3（直接呼叫重用）**：於新會話中透過 Antigravity 自動探索並載入 `interactive-ml` Skill，以設定檔 [configs/energy_efficiency.json](configs/energy_efficiency.json) 驅動同一套管線與網站完成 Problem 2，完整呼叫證據與實驗數據紀錄於 [docs/skill_execution.md](docs/skill_execution.md)。

---

## 5. 系統架構與目錄結構（Static-First）

採用無後端伺服器之靜態架構（無 React、Next.js、Flask、FastAPI 或資料庫）：
`configs/*.json + data/* → Python 離線訓練與診斷 → website/data/*.json → HTML/CSS/Vanilla JS + Chart.js → GitHub Actions → GitHub Pages`。

```text
AIoT_DA_DIC2/
├── .agents/skills/interactive-ml/
│   ├── SKILL.md                        # Antigravity Workspace Skill（W2）
│   └── templates/problem_config.json   # 新題目設定檔範本
├── .github/workflows/pages.yml         # GitHub Pages 靜態自動部署工作流程（W4）
├── MyPlan/design.md                    # W0 專案規劃與設計文件
├── configs/
│   ├── startups.json                   # Problem 1 設定檔
│   └── energy_efficiency.json          # Problem 2 設定檔
├── data/
│   ├── 50_Startups.csv                 # Problem 1 資料集
│   └── energy_efficiency.csv           # Problem 2 驗證後資料集（UCI #242）
├── docs/
│   ├── skill_execution.md              # Skill 驗證（W2）與 Problem 2 重用（W3）紀錄
│   ├── submission.md                   # 最終繳交摘要與檢核清單（W4）
│   └── screenshots/                    # 實機網站截圖
├── src/
│   ├── preprocessing.py                # 資料驗證、80/20 切分與跨折穩定類別編碼器
│   ├── feature_selection.py            # 六組特徵選擇與防洩漏 Nested / Outer 5-fold CV
│   ├── modeling.py                     # Statsmodels OLS、降秩偵測與 95% PI 參數
│   └── export_web_data.py              # 嚴格 JSON 匯出、registry 更新與 results/ 輸出
├── website/
│   ├── index.html                      # 共用單頁式繁體中文互動儀表板
│   ├── style.css                       # 桌面與行動裝置響應式樣式
│   ├── app.js                          # 動態渲染、Chart.js 圖表與瀏覽器端即時推論
│   └── data/                           # registry.json、startups.json、energy_efficiency.json
├── results/
│   ├── problem_01/                     # Problem 1 評估結果（CSV / JSON）
│   └── problem_02/                     # Problem 2 評估結果（CSV / JSON）
├── tests/
│   ├── test_pipeline.py                # Problem 1 防洩漏、JSON 與 Py/JS 一致性測試
│   └── test_energy_efficiency.py       # Problem 2 上限、降秩與 Py/JS 一致性測試
├── main.py                             # 設定檔驅動之主執行入口
├── requirements.txt
├── AGENTS.md
└── README.md
```

---

## 6. 本機執行與測試指令

```powershell
# 1. 安裝相依套件
pip install -r requirements.txt

# 2. 執行雙題目離線分析與網站 JSON 匯出
python main.py --config configs/startups.json
python main.py --config configs/energy_efficiency.json

# 3. 執行自動化測試（防資料洩漏、JSON 無 NaN/Inf、Python/JS 預測與 95% PI 一致性）
python -m pytest -v

# 4. 本機啟動靜態伺服器預覽網站（開啟 http://127.0.0.1:8765/）
python -m http.server 8765 --bind 127.0.0.1 --directory website
```

---

## 7. 已知限制（Known Limitations）

1. **OLS 推論前提與選擇後推論**：係數 p 值、95% 信賴區間與 95% 預測區間均以線性、常態與同質變異數假設為前提，且未針對特徵選擇後推論（post-selection inference）進行額外校正。
2. **高度多重共線性與建築幾何耦合**：Problem 2 原始資料源自 12 種固定體積原型建築，即使排除 `Wall Area` 解除完全降秩，剩餘幾何特徵間仍具高 VIF（> 30–112）；互動滑桿任意組合未必對應可行建築，系統已提供設定檔驅動之約束提醒。
3. **小樣本變異與線性模型邊界**：Problem 1 僅 50 筆（測試集 10 筆），測試指標對切分敏感；兩題皆以多元線性迴歸為限，未加入高次交互作用或非線性模型。
4. **靜態載入依賴**：網站透過 `fetch()` 載入 JSON（需經由 HTTP 伺服器或 GitHub Pages 開啟，不可直接以 `file://` 開啟），Chart.js 透過 jsDelivr CDN 載入。

---

## 8. 開發里程碑（Roadmap）

- [x] **W0 — Initialization & Planning**：檢視參考專案、初始化儲存庫、撰寫規劃與協作規範。
- [x] **W1 — Problem 1 Implementation**：實作 50 Startups 分析管線、互動網站與防洩漏自動化測試。
- [x] **W2 — Skill Extraction**：萃取 `.agents/skills/interactive-ml/SKILL.md` 與設定檔範本，並驗證 Problem 1 逐位元重現。
- [x] **W3 — Problem 2 Implementation**：於新會話自動探索並直接呼叫 `interactive-ml` Skill 完成 Building Energy Efficiency 分析與雙題目整合。
- [x] **W4 — Deployment & Submission**：已完成 `.github/workflows/pages.yml` 自動部署（[Deployment Run #2](https://github.com/sam052003/AIoT_DA_DIC2/actions/runs/50515791968)）、實機截圖與 [docs/submission.md](docs/submission.md)，並於 `2026-12-20` 通過線上公開網址 https://sam052003.github.io/AIoT_DA_DIC2/ 之雙題目桌面與手機實機驗證。

---

## 9. 參考專案與資料來源致謝

本專案以以下兩個課堂專案作為功能範疇與呈現方式參考，並完全獨立實作：
- Reference A: [huanchen1107/AIoT-DIC2-MultipleLR](https://github.com/huanchen1107/AIoT-DIC2-MultipleLR)（[Demo](https://huanchen1107.github.io/AIoT-DIC2-MultipleLR/)）
- Reference B: [bogerneal/1014](https://github.com/bogerneal/1014)（[Demo](https://bogerneal.github.io/1014/#methodology)）
- Dataset 1: [50 Startups CSV](https://gist.githubusercontent.com/GaneshSparkz/b5662effbdae8746f7f7d8ed70c42b2d/raw/faf8b1a0d58e251f48a647d3881e7a960c3f0925/50_Startups.csv)
- Dataset 2: A. Tsanas & A. Xifara (2012), *Accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools*, Energy and Buildings, Vol. 49, pp. 560–567（[UCI #242](https://archive.ics.uci.edu/dataset/242/energy+efficiency), DOI `10.24432/C51307`）
