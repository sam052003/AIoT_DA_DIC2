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

## 3. W3：直接套用 Skill 至 Problem 2（Building Energy Efficiency）

> **狀態：尚未執行（待 W2 PR 審查並合併至 `main` 後，於 W3 里程碑執行並補齊以下實證欄位）。**

W3 執行時將於此處記錄：
- 實際觸發 `.agents/skills/interactive-ml/SKILL.md` 的方式與設定檔（`configs/energy_efficiency.json`）。
- 資料驗證結果（768 筆、目標 `Heating Load (Y1)`、排除 `Cooling Load (Y2)`、14 個編碼特徵）。
- 大特徵空間上限（`exhaustive_max_k_when_capped = 4`、手動勾選停用提示）與完全共線性（`Surface Area = Wall Area + 2 * Roof Area`）之 `null` 診斷處理結果。
- 實際評估指標、共用網站雙題目切換驗證與測試結果。
