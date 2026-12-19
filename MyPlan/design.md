# Interactive Machine Learning Lab — 專案設計文件（W0）

> 課程：研究所 AIoT Data Analytics（DIC2）  
> 性質：輕量級課堂互動式機器學習與可重用 Agent Skill 實作專題  
> 網站語言：繁體中文（保留標準英文 ML 術語）

---

## 1. 專案目標與參考專案分析

### 1.1 作業核心要求
1. 完成兩個多元線性迴歸（Multiple Linear Regression）題目，並擇一作為最終繳交主題（**暫定以 Problem 2：Building Energy Efficiency 作為最終繳交主題**）。
2. 第二個題目必須直接重用從第一個題目萃取出的 **Antigravity Workspace Skill**（或 Workflow），而非複製整份程式碼。
3. 建立可透過 GitHub Pages 公開存取的輕量級互動式機器學習網站。

### 1.2 參考專案重點與本專案獨立設計方向

| 面向 | Reference A (`huanchen1107/AIoT-DIC2-MultipleLR`) | Reference B (`bogerneal/1014`) | 本專案（獨立設計與改進） |
| :--- | :--- | :--- | :--- |
| **部署與架構** | Flask API + Vercel + 靜態備援頁 | 純靜態網站（Python 匯出 `data.js` → GitHub Pages） | **純 Static-First 架構**：Python 離線訓練匯出 JSON → Vanilla JS + Chart.js → GitHub Pages |
| **特徵選擇呈現** | 5 種演算法 × 特徵數 `k=1..5` 切換、全部比較、RMSE / R² 雙折線圖 | 自由勾選全部 31 個非空特徵組合 + 外層 5-fold CV 方法比較表 | **整合兩者優點**：保留 6 種方法（Baseline + 5 種特徵選擇）與 `k` 值進程比較圖，並於小特徵空間開放手動子集合勾選 |
| **統計診斷與推論** | 動態迴歸方程式、係數表（β、SE、t、p、CI、VIF）、離群殘差表 | 實際 vs. 預測圖、殘差圖、係數表（p、CI、VIF）、精確 **95% 預測區間** | 完整提供動態方程式、係數表、實際/預測圖、殘差圖、有效條件下的 **VIF / p-value / 95% PI** |
| **方法嚴謹度** | 測試集 RMSE 標示 sweet spot（存在測試集選模風險） | 嚴格區分訓練集 CV 選模與測試集評估、防資料洩漏 | **強制防資料洩漏**：所有前處理與特徵選擇僅限訓練集，一律以**訓練集 5-fold CV RMSE** 決定推薦子集合 |
| **擴充與重用性** | 單一資料集寫死 | 單一資料集寫死 | **設定檔驅動（`configs/*.json`）+ 雙題目切換器 + Workspace Skill 重用** |

---

## 2. 問題定義（Problem Definitions）

### Problem 1：50 Startups Profit Prediction（建立可重用流程）
- **資料來源**：[50_Startups.csv](https://gist.githubusercontent.com/GaneshSparkz/b5662effbdae8746f7f7d8ed70c42b2d/raw/faf8b1a0d58e251f48a647d3881e7a960c3f0925/50_Startups.csv)（50 筆觀測值）
- **預測目標（Target）**：`Profit`（連續數值）
- **原始輸入特徵（4 個）**：
  - 數值特徵（3）：`R&D Spend`、`Administration`、`Marketing Spend`
  - 類別特徵（1）：`State`（`California`、`Florida`、`New York`）
- **編碼策略**：One-Hot Encoding（`drop_first=True`，以 `California` 為基準類別）→ 共 **5 個編碼後特徵**（$2^5 - 1 = 31$ 個非空子集合）。
- **角色定位**：於 W1 建立標準化的 Python 分析管線與共用前端儀表板，並於 W2 萃取出可重用的 Antigravity Skill。

### Problem 2：Building Energy Efficiency（暫定最終繳交主題）
- **資料來源**：[UCI Machine Learning Repository #242（Energy Efficiency）](https://archive.ics.uci.edu/dataset/242/energy+efficiency)（768 筆建築模擬資料）
- **預測目標（Target）**：`Heating Load (Y1)`（連續數值）
- **排除欄位**：明確排除 `Cooling Load (Y2)`，不納入任何特徵或前處理流程。
- **原始輸入特徵（8 個）**：
  - 數值特徵（6）：`Relative Compactness`、`Surface Area`、`Wall Area`、`Roof Area`、`Overall Height`、`Glazing Area`
  - 類別特徵（2）：
    - `Orientation`（4 類別：2, 3, 4, 5 → 3 個 dummy 變數，以最小類別為基準）
    - `Glazing Area Distribution`（6 類別：0, 1, 2, 3, 4, 5 → 5 個 dummy 變數，以 0 為基準）
- **編碼後特徵數**：共 **14 個編碼後特徵**（$2^{14} - 1 = 16,383$ 個非空子集合）。
- **已預先識別的技術邊界（W3 重點處理）**：
  1. **窮舉搜尋計算上限**：14 個特徵的完全窮舉過大，依設定檔套用明確且透明的上限（見第 4 節），絕不靜默以其他演算法替代。
  2. **完全共線性（Rank Deficiency）**：此資料集存在已知幾何恆等式 `Surface Area = Wall Area + 2 * Roof Area`。當三個變數同時入選時，設計矩陣為奇異／降秩（rank-deficient），此時 VIF 為無限大且 OLS 共變異數矩陣可能不可逆。管線將自動偵測矩陣秩（`matrix_rank`）與數值有效性，將無效的 `VIF`、`p-value` 或 `95% PI` 輸出為 `null`（確保合法 JSON），並在前端清楚說明原因。
- **角色定位**：於 W3 直接呼叫 `.agents/skills/interactive-ml/SKILL.md` 搭配 `configs/energy_efficiency.json` 完成分析與網站整合。

---

## 3. 技術架構（Static-First Architecture）

```text
configs/<problem>.json + data/<dataset>
          │
          ▼  [離線 Python 管線：main.py & src/*.py]
   Pandas / NumPy / Scikit-learn / Statsmodels
   (資料驗證 → 80/20 切分 → 訓練集前處理與特徵選擇 → OLS 擬合與診斷)
          │
          ├──▶ results/problem_0X/      (CSV / JSON 實驗紀錄與摘要)
          └──▶ website/data/<id>.json   (前端消費的結構化模型與診斷資料)
                    │
                    ▼  [純靜態前端：website/index.html, style.css, app.js]
             HTML + CSS + Vanilla JS + Chart.js
             (題目切換、演算法與 k 值視覺化、即時線性預測與 95% PI)
                    │
                    ▼  [GitHub Actions: .github/workflows/pages.yml]
               GitHub Pages 靜態託管
```

### 3.1 推論與訓練邊界說明
- **離線訓練（Python）**：資料切分、特徵縮放、交叉驗證、特徵選擇、OLS 係數估計、共變異數矩陣與診斷統計量皆由 Python 預先計算完成。
- **瀏覽器端推論（JavaScript）**：網頁載入 JSON 後，使用者調整輸入參數時，前端直接套用與訓練一致的類別編碼規則及匯出係數計算即時預測值 $\hat{y} = x^T \hat{\beta}$，並在共變異數矩陣有效時計算新觀測值的 95% 預測區間：
  $$\hat{y} \pm t_{0.975,\, df}\sqrt{x^T \hat{\Sigma} x + \hat{\sigma}^2}$$
- 網站不包含任何後端伺服器（無 Flask/FastAPI/React/Next.js/DB），亦不會在瀏覽器內偽造未預先訓練的子集合數值。

### 3.2 JSON 資料契約概要（`website/data/<problem_id>.json`）
- `meta`：題目名稱、描述、資料來源、目標變數、隨機亂數種子（42）、訓練／測試筆數。
- `features`：原始特徵定義（數值範圍、預設值、類別選項與基準類別）與編碼後特徵清單。
- `algorithms`：各特徵選擇方法在不同特徵數 `k` 對應的子集合索引鍵、CV RMSE、CV R²、Test RMSE、Test MAE、Test R²，以及 Exhaustive Search 是否套用上限之標記。
- `recommended`：依訓練集 5-fold CV RMSE 最低所選出的推薦方法與特徵子集合。
- `models`：以排序後特徵索引為鍵（如 `"0-2"`）的模型字典，包含 OLS 係數、SE、p-value（有效時）、95% CI、VIF（有效時）、rank-deficiency 旗標、測試集實際 vs. 預測與殘差點位，以及瀏覽器端預測所需參數（`intercept`、`coefficients`、`covariance`、`mse_resid`、`t95`、`pi_valid`）。
- `capabilities`：如 `manual_subset_supported`（當 $p \le 8$ 時匯出全部 $2^p - 1$ 組合供自由勾選；$p > 8$ 時僅開放已預先計算的模型子集合，避免體積膨脹與數值偽造）。

---

## 4. 機器學習方法論（Simplified CRISP-DM）

依精簡 CRISP-DM 六階段執行：
1. **Business Understanding**：界定迴歸預測問題、目標變數與可解釋性需求。
2. **Data Understanding**：檢查筆數、欄位型別、缺失值、數值分布與類別頻次。
3. **Data Preparation**：
   - 依設定檔排除非輸入欄位（如 Problem 2 的 `Cooling Load`）。
   - 固定規則進行類別編碼（One-Hot Encoding，`drop_first=True`）。
   - 以 `random_state = 42` 執行固定 **80/20 train/test split**。
   - 特徵標準化（`StandardScaler`）僅在訓練集（及各 CV 折內部）`fit`，嚴防資料洩漏。
4. **Modeling**（以 OLS Multiple Linear Regression 作為所有子集合的最終預測模型，並比較以下 6 組方法）：
   - **Baseline**：全部編碼後特徵（All Features）。
   - **Lasso-based Feature Selection**：訓練集內以 `StandardScaler + LassoCV`（5-fold CV）取得正則化係數排序，依絕對值由大到小形成 `k = 1..p` 路徑並標記非零子集合。
   - **ElasticNet-based Feature Selection**：訓練集內以 `StandardScaler + ElasticNetCV`（5-fold CV）取得係數排序與 `k = 1..p` 路徑。
   - **Recursive Feature Elimination (RFE)**：訓練集內以 `StandardScaler + RFE(LinearRegression)` 依遞迴消除排名產生 `k = 1..p` 子集合。
   - **Sequential Forward Selection (SFS)**：訓練集內以 5-fold CV RMSE 貪婪前向加入特徵，產生 `k = 1..p` 子集合。
   - **Exhaustive Feature Selection**：
     - 當編碼後特徵數 $p \le 10$（如 Problem 1，$p=5$，共 31 組）：評估**全部 $2^p - 1$ 個非空子集合**，取每個 `k` 中訓練集 5-fold CV RMSE 最低者。
     - 當 $p > 10$（如 Problem 2，$p=14$）：套用明確紀錄的計算上限 `exhaustive_max_k = 4`（窮舉 $k=1 \dots 4$ 共 1,470 個子集合，並額外保留全特徵 $k=p$ 作為對照），於結果與網站明確標註「受限於組合爆炸僅窮舉至 $k=4$」，**絕不以其他演算法暗中替代**。
5. **Evaluation**：
   - 所有候選子集合均以訓練集 **5-fold CV RMSE**（與 CV R²）進行比較與選模。
   - 保留的 20% 測試集僅用於最終成效回報：**RMSE、MAE、R²**，並輸出迴歸係數、方程式、殘差分析、VIF 與 p-value（有效時）及 95% 預測區間（有效時）。
6. **Deployment**：匯出 JSON 模型資料供靜態網站載入，並透過 GitHub Actions 部署至 GitHub Pages。

---

## 5. 互動式網站功能規劃（Single-Page Dashboard）

共用單頁式響應式儀表板（支援桌面與行動裝置），頂部提供 **題目切換器（Problem Selector）**，可即時在 Problem 1 與 Problem 2 之間切換，並包含五大區塊：

- **A. 總覽（Overview）**：問題背景、資料集規模與切分摘要、預測目標、CV 推薦模型表現卡片（CV RMSE、Test RMSE、MAE、R²）。
- **B. 特徵選擇（Feature Selection）**：
  - 演算法選擇器（Baseline / Lasso / ElasticNet / RFE / SFS / Exhaustive / 全部比較）。
  - 特徵數滑桿（`k`）與目前入選特徵清單。
  - 手動特徵子集合勾選器（於支援全子集合匯出的資料集啟用；大特徵空間顯示明確提示並提供已預先計算組合切換）。
  - Chart.js 互動圖表：**RMSE vs. 特徵數**、**R² vs. 特徵數**。
  - 跨演算法比較表與「訓練集 CV 推薦子集合」醒目標示。
- **C. 模型分析（Model Analysis）**：
  - 動態迴歸方程式（隨演算法／`k`／子集合即時更新）。
  - 迴歸係數表（$\beta$、SE、p-value、95% CI、VIF；降秩或共線性無效時顯示清楚說明）。
  - 測試集 **Actual vs. Predicted 散布圖** 與 **殘差圖（Residual Plot）**。
- **D. 互動式預測（Interactive Prediction）**：
  - 數值特徵輸入框與同步滑桿、類別特徵下拉選單。
  - 即時計算預測結果與 **95% 預測區間**（有效時顯示；若超出訓練分布範圍提供外推提醒）。
  - 一鍵重設按鈕，並清楚註記此為使用離線訓練係數的瀏覽器端即時推論。
- **E. 方法說明（Methodology）**：精簡 CRISP-DM 步驟、特徵選擇演算法原理、資料來源、訓練／測試防洩漏規範，以及 Antigravity Skill 重用架構說明。

---

## 6. Antigravity Workspace Skill 重用策略

經核對本機 Antigravity Customization System 規範（`agy-customizations`），確認支援專案內 Workspace Skill 路徑：

```text
.agents/skills/interactive-ml/SKILL.md
```

- **格式規範**：包含合法 YAML frontmatter（`name: interactive-ml` 與清楚描述觸發時機的 `description`），由 Antigravity 自工作區根目錄自動探索並採漸進式揭露（Progressive Disclosure）。
- **驅動方式**：透過每個題目獨立的設定檔（`configs/startups.json`、`configs/energy_efficiency.json`）驅動共用的 Python 管線與共用前端資料註冊表（`website/data/registry.json`）。
- **Skill 涵蓋之 8 個標準步驟**：
  1. 載入與驗證新資料集（欄位、型別、缺失值）。
  2. 建立題目設定檔（指定 target、排除欄位、數值／類別特徵與基準類別、exhaustive 上限）。
  3. 執行訓練集專用前處理與固定 80/20 切分。
  4. 執行 Baseline 與 5 種特徵選擇演算法（含 5-fold CV）。
  5. 擬合 OLS 模型並產出診斷統計（RMSE、MAE、R²、VIF、p-value、殘差、95% PI 參數）。
  6. 匯出前端消費之 JSON 模型檔案與 `results/` 報告。
  7. 註冊新題目至共用網站設定（不複製 HTML/CSS/JS）。
  8. 執行自動化驗證（JSON 合法性、無 NaN/Inf、預測數值一致性、頁面載入檢查）。
- **重用佐證**：W3 實作 Problem 2 時，將直接依此 Skill 執行並於 `docs/skill_execution.md` 紀錄實際呼叫過程、指令與輸出驗證結果。

---

## 7. 建議目錄結構與開發里程碑（W0–W4）

### 7.1 目標目錄結構
```text
AIoT_DA_DIC2/
├── .agents/skills/interactive-ml/SKILL.md
├── .github/workflows/pages.yml
├── MyPlan/design.md
├── configs/
│   ├── startups.json
│   └── energy_efficiency.json
├── data/
├── src/
│   ├── preprocessing.py
│   ├── feature_selection.py
│   ├── modeling.py
│   └── export_web_data.py
├── website/
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   └── data/
├── results/
│   ├── problem_01/
│   └── problem_02/
├── docs/skill_execution.md
├── assets/screenshots/
├── main.py
├── requirements.txt
├── AGENTS.md
├── .gitignore
└── README.md
```

### 7.2 里程碑規劃

| 里程碑 | 階段目標 | 核心產出 | 狀態 |
| :--- | :--- | :--- | :--- |
| **W0** | 專案初始化與架構規劃 | 參考專案分析、初始化 `main`、`README.md`、`AGENTS.md`、`MyPlan/design.md`、`.gitignore` 與 W0 PR | 進行中（本階段） |
| **W1** | Problem 1（50 Startups）實作 | `configs/startups.json`、共用 Python 管線（`src/`、`main.py`）、真實評估結果與共用互動式網站（`website/`） | 待 W0 審查後啟動 |
| **W2** | 可重用 Skill 萃取 | `.agents/skills/interactive-ml/SKILL.md`、設定檔驅動驗證與文件化 | 待 W1 完成 |
| **W3** | Problem 2（Energy Efficiency）實作 | 直接套用 Skill 執行 `configs/energy_efficiency.json`、整合至共用網站、撰寫 `docs/skill_execution.md` | 待 W2 完成 |
| **W4** | 部署與最終繳交 | 雙題目完整驗證、GitHub Pages 自動部署、實機截圖、完整 `README.md` 與公開網址確認 | 待 W3 完成 |
