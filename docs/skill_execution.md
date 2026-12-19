# Antigravity Workspace Skill 執行與驗證紀錄

本文件記錄可重用 Workspace Skill（`interactive-ml`）之建立、驗證與跨題目重用證據，並明確區分 **W2（Skill 建立與 Problem 1 重現驗證）** 與 **W3（後續 Problem 2 實際套用）**。

---

## 1. Skill 基本資訊與呼叫機制

- **Skill 名稱**：`interactive-ml`
- **Skill 路徑**：`.agents/skills/interactive-ml/SKILL.md`
- **設定檔範本**：`.agents/skills/interactive-ml/templates/problem_config.json`
- **Antigravity 探索與呼叫機制**（已對照本機內建 `agy-customizations` 規範確認）：
  - Antigravity 會自工作區根目錄自動探索 `.agents/skills/*/SKILL.md`。
  - 採漸進式揭露（Progressive Disclosure）：會話啟動時載入 YAML frontmatter 中的 `name` 與 `description`；當使用者請求符合描述或直接指名使用 `interactive-ml` Skill 時，Agent 會讀取 `SKILL.md` 並依步驟執行。

---

## 2. W2：Skill 建立與 Problem 1 重現驗證（已完成）

### 2.1 實際驗證方式說明（誠實紀錄）
由於 `.agents/skills/interactive-ml/SKILL.md` 係於 W2 當前對話中新建完成，當前會話啟動時的 `<skills>` 清單尚未包含此新建檔案；因此本次 W2 驗證係**直接依照新建之 `SKILL.md` 七步驟手冊**，在不修改任何共用 `src/` 或 `website/` 程式碼的前提下，針對 Problem 1（`configs/startups.json`）完整重跑管線、測試與瀏覽器驗證。待 W2 合併並於 W3 開啟新會話時，將直接透過 Antigravity Workspace Skill 自動探索機制觸發呼叫並於第 3 節補充實證紀錄。

### 2.2 執行指令與設定檔

- **使用設定檔**：`configs/startups.json`（並驗證 `.agents/skills/interactive-ml/templates/problem_config.json` 與其 16 個頂層欄位完全相容）
- **實際執行指令**：
  1. 範本結構相容性檢查：驗證 `templates/problem_config.json` 與 `configs/startups.json` 欄位集合一致（`TEMPLATE_SCHEMA_MATCH=OK`，16 top-level keys）。
  2. 執行共用 ML 管線：
     ```powershell
     python main.py --config configs/startups.json
     ```
  3. 執行自動化測試：
     ```powershell
     python -m pytest -v
     ```
  4. 啟動靜態網站並以 Headless Chrome 執行端對端驗證：
     ```powershell
     python -m http.server 8765 --bind 127.0.0.1 --directory website
     ```

### 2.3 產出檔案與 W1 結果比對

重跑後產出以下檔案，經 `Get-FileHash -Algorithm SHA256` 與 `git diff` 比對 W1（`ab25ad311b62d2a18a06cc6bbefe2689bf983925`）結果，**五個輸出檔案均為逐位元完全一致（0 數值差異）**：

| 產出檔案 | W1 vs. W2 SHA256 比對 | 關鍵驗證指標 |
| :--- | :--- | :--- |
| `website/data/startups.json` | 完全一致（`00AEE32D...`） | 31 組非空子集合、6 組方法、無 `NaN`/`Infinity` |
| `website/data/registry.json` | 完全一致（`DBB9644C...`） | 正確保留 `startups` 註冊項目 |
| `results/problem_01/evaluation_summary.json` | 完全一致（`FEA80DF4...`） | 推薦模型 Lasso (`k=3`)，Nested CV RMSE `9,495.81 ± 3,174.76` |
| `results/problem_01/feature_selection_comparison.csv` | 完全一致（`A1E2387E...`） | Test RMSE `8,995.91`、MAE `6,979.15`、R² `0.9001` |
| `results/problem_01/all_subsets_metrics.csv` | 完全一致（`5BCF4BD7...`） | 31 組模型皆為有限數值 |

### 2.4 測試與瀏覽器驗證結果

- **`pytest -v`**：**6 / 6 全部通過（13.07s）**，涵蓋 JSON 完整性與 31 組模型驗證、測試集擾動防洩漏、未見類別防洩漏、CV 訓練折缺少類別之欄位穩定性、降秩安全處理、以及 `website/app.js` 與 Python / `statsmodels.OLS.get_prediction()` 預測與 95% PI 一致性（`< 1e-6`）。
- **Headless Chrome 瀏覽器驗證**：**0 console error**；演算法切換（「全部演算法 Nested CV 比較」、`Baseline` `k = 5`）、`k` 滑桿（`Lasso` `k = 1`）、手動子集合勾選（`k = 2`）、即時預測（`$149,358.98`，95% PI `$127,941.01 ～ $170,776.95`）與重設（`$132,307.59`）皆正常；桌面（`1360×960`）與手機（`390×844`）無水平溢出。
- **共用程式碼異動**：**無需修改**任何 `src/`、`main.py` 或 `website/` 檔案，確認 W1 既有的設定檔驅動架構已可直接支援跨資料集重用。

---

## 3. W3：直接套用 Skill 至 Problem 2（Building Energy Efficiency，已完成）

### 3.1 實際 Skill 探索與呼叫證據（與 W2 明確區分）
- **與 W2 之差異**：W2 因 Skill 係於會話途中新建，僅能手動依手冊重現驗證；進入 W3 新會話後，Antigravity **正式透過內建工作區探索機制自動載入 `interactive-ml` Skill**（會話系統 `<skills>` 清單直接列出 `interactive-ml (c:\Users\sam98\Desktop\AIoT_DA_DIC2\.agents\skills\interactive-ml\SKILL.md)`）。
- **實際呼叫流程**：收到 W3 任務後，Agent 依 `<skills>` 規範優先讀取 `.agents/skills/interactive-ml/SKILL.md` 與設定檔範本 `.agents/skills/interactive-ml/templates/problem_config.json`，並嚴格按照其 7 步驟流程完成 Problem 2 建置與驗證，未重新設計或複製管線與網站。

### 3.2 資料來源、驗證與設定檔
- **官方來源**：UCI Machine Learning Repository #242 — Energy Efficiency（`https://archive.ics.uci.edu/dataset/242/energy+efficiency`，DOI: `10.24432/C51307`，原作者 A. Tsanas & A. Xifara, *Energy and Buildings* 2012；由官方 `ENB2012_data.xlsx` 轉存為具官方欄位名稱之 `data/energy_efficiency.csv`）。
- **實測資料驗證**：
  - 總筆數 **768 筆**、10 欄（8 輸入 + 2 目標）、**0 筆缺失值**。
  - 預測目標：`Heating Load (Y1)`（原始 UCI 檔案中繼資料未標註單位欄位，依原論文 Tsanas & Xifara 2012 定義為 `kWh/m²`）；明確排除 `Cooling Load (Y2)`。
  - 類別欄位實測值：`Orientation` = `[2, 3, 4, 5]`（4 類別 → 3 dummy，基準 `2`）；`Glazing Area Distribution` = `[0, 1, 2, 3, 4, 5]`（6 類別 → 5 dummy，基準 `0`；交叉表驗證 `0` 僅於 `Glazing Area = 0` 時出現）。
  - 編碼後特徵數：**14 個**（6 數值 + 3 Orientation dummies + 5 Glazing Area Distribution dummies）。
  - 固定切分（`random_state = 42`、80/20）：訓練集 **614 筆**、保留測試集 **154 筆**。
  - 幾何共線性實測：`max |Surface Area - (Wall Area + 2 × Roof Area)| = 0.0`（全部 768 筆皆精確成立）。
- **設定檔**：由 `.agents/skills/interactive-ml/templates/problem_config.json` 建立 `configs/energy_efficiency.json`，採用物理上合法的建築預設輸入（`Relative Compactness = 0.79`、`Surface Area = 637.0`、`Wall Area = 343.0`、`Roof Area = 147.0`、`Overall Height = 7.0`、`Glazing Area = 0.25`、`Orientation = 2`、`Glazing Area Distribution = 1`）。

### 3.3 實際執行指令與產出檔案
- 執行共用管線：
  ```powershell
  python main.py --config configs/energy_efficiency.json
  ```
  實測總執行時間：**14.19 秒**。
- 產出與更新檔案：
  - `website/data/energy_efficiency.json`（30 組預計算模型、`manual_subset_supported = false`、嚴格合法 JSON）
  - `website/data/registry.json`（保留 `startups` 並新增 `energy_efficiency`）
  - `results/problem_02/feature_selection_comparison.csv`
  - `results/problem_02/all_subsets_metrics.csv`
  - `results/problem_02/evaluation_summary.json`

### 3.4 實際評估指標（Nested / Outer 5-fold CV 與保留測試集）

| 方法 | 特徵數 | Nested / Outer CV RMSE (± SD) | 測試集 RMSE | 測試集 MAE | 測試集 R² | 降秩狀態 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RFE**（CV 推薦） | 10 | **2.8178 ± 0.1376** | **2.8638** | **2.0513** | **0.9213** | Full-rank |
| **SFS** | 10 | 2.8223 ± 0.1341 | 2.8638 | 2.0513 | 0.9213 | Full-rank |
| **Baseline (All Features)** | 14 | 2.8285 ± 0.1381 | 2.8723 | 2.0590 | 0.9209 | **Rank-deficient** |
| **Lasso (L1)** | 12 | 2.8315 ± 0.1330 | 2.8724 | 2.0587 | 0.9208 | Full-rank |
| **ElasticNet (L1 + L2)** | 12 | 2.8341 ± 0.1348 | 2.8724 | 2.0587 | 0.9208 | Full-rank |
| **Exhaustive**（上限 `k <= 4`） | 4 | 2.9351 ± 0.1669 | 3.0514 | 2.1853 | 0.9107 | Full-rank |

- **推薦模型**：**RFE（k = 10）**，排除 `Wall Area`（解除 `Surface Area = Wall Area + 2 × Roof Area` 之完全線性相依，使設計矩陣恢復滿秩）與 3 個 `Orientation` dummy；因 RFE 在 5 個外層折皆選出相同 10 特徵組合，其 Nested / Outer 5-fold CV RMSE 與 Fixed-Subset 5-fold CV RMSE 皆為 `2.8178 ± 0.1376 kWh/m²`，保留測試集 RMSE `2.8638 kWh/m²`、MAE `2.0513 kWh/m²`、R² `0.9213`。
- **滿秩（Full-Rank）與高度多重共線性之區分**：滿秩僅表示解除完全共線性（rank deficiency），使共變異數矩陣可逆並能計算 VIF、p 值與 95% PI，**並不代表所有多重共線性已被消除**；推薦之 RFE `k = 10` 模型中，`Relative Compactness`（VIF = `105.05`）、`Surface Area`（VIF = `112.37`）與 `Roof Area`（VIF = `32.11`）仍存在高度非完全多重共線性，且 OLS 推論與 95% 預測區間皆以模型假設為前提且未做選擇後推論（post-selection inference）校正。

### 3.5 計算上限與降秩處理紀錄
- **Exhaustive Search 上限**：14 個編碼特徵共有 `16,383` 個理論非空子集合；依 `exhaustive_max_k_when_capped = 4` 僅窮舉 `k = 1..4` 共 **1,470 個不重複候選子集合**（跨 1 次完整訓練集 + 5 個外層 CV 折 × 5 個內層 CV 折共計 `44,100` 次 OLS 內部擬合），未以任何啟發式演算法暗中替代；網頁端停用任意手動子集合勾選（僅提供 30 組預計算模型）。
- **降秩（Rank Deficiency）處理**：30 組匯出模型中有 4 組（`k = 11, 12, 13, 14` 同時包含 `Surface Area`、`Wall Area`、`Roof Area`）偵測為 `rank_deficient = true`，其 SE、t 值、p 值、95% CI、VIF 與共變異數矩陣全數安全匯出為 `null`（`pi_valid = false`），網站同步顯示黃色警告橫幅並明確區分點預測與有效統計推論。

### 3.6 測試、瀏覽器驗證與共用程式微調
- **`pytest -v`**：**9 / 9 全部通過（14.26s）**（`tests/test_energy_efficiency.py` 3 項 + `tests/test_pipeline.py` 6 項 Problem 1 迴歸測試）。
- **Headless Chrome 多題目驗證**：**0 console error**；完整驗證 Problem 1 → Problem 2 → Problem 1 切換、Exhaustive `k` 滑桿上限 `4`、14 個手動勾選停用提示、Baseline 降秩警告與 `不可計算` 欄位、幾何恆等式違規提醒與重設功能，以及桌面（`1360×960`）與手機（`390×844`，`scrollWidth = 390`）零水平溢出。
- **最小化共用程式調整（純設定檔驅動，無 Problem 2 寫死）**：
  - `src/preprocessing.py`：支援類別選項可選填 `short_label`（未填時沿用原值，Problem 1 零影響）。
  - `src/modeling.py`：強化通用降秩警告說明，明確區分點預測與統計推論。
  - `src/export_web_data.py`：支援類別控制項可選填 `default_value`，以及透傳選用之 `input_constraints` 設定。
  - `website/index.html`、`website/app.js`：新增通用設定檔驅動之輸入約束提醒（`linear_equality` 與 `zero_category_coupling`），不寫死特定資料集欄位。
- **已知限制**：建築模擬資料由 12 種原型幾何組成，高度耦合且線性模型未包含交互作用項（如高次或非線性熱傳效應），因此線性迴歸殘差仍保留部分結構性誤差；互動滑桿任意調整單一幾何欄位時可能偏離實際可行建築。

---

## 4. W4：GitHub Pages 正式環境線上驗證紀錄（`2026-12-20`）

- **正式公開網址**：https://sam052003.github.io/AIoT_DA_DIC2/
- **GitHub Pages Deployment Run #2**：https://github.com/sam052003/AIoT_DA_DIC2/actions/runs/50515791968（合併 Commit `d23f1b339cb6fe4b4e340635d7537e12c226ab83`）
- **實機瀏覽器驗證結果（Headless Chrome，直接連線正式公開網址）**：
  - 全部核心資源（主頁、`style.css`、`app.js`、`data/registry.json`、`data/startups.json`、`data/energy_efficiency.json`、`Chart.js` CDN）皆回傳 **HTTP 200**，**0 失敗網路請求、0 Console 錯誤**。
  - 驗證 Problem 1（50 Startups）與 Problem 2（Building Energy Efficiency）雙向題目切換、6 種方法與「全部演算法比較」、`k` 滑桿、Problem 1 手動勾選與 Problem 2 停用手動勾選、Exhaustive `k = 1..4` 上限、4 張 Chart.js 圖表、動態方程式與係數診斷表、Baseline 降秩警告與 `不可計算` 標示、幾何與開窗物理約束提醒、即時預測與 95% 預測區間及重設按鈕均運作正常。
  - 桌面（`1400×1000`）與手機（`390×844`）於雙題目下皆無水平溢出（`scrollWidth == innerWidth`）。


