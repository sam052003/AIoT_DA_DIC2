# AIoT-DA DIC2 最終繳交摘要（Submission Preparation）

> **繳交狀態**：**尚未繳交（待學生本人至課程平台正式提交）**。所有開發、部署與線上公開網站實機驗證已於 `2026-12-20` 完成就緒，僅剩學生最終繳交確認。

---

## 1. 基本資訊

- **作業名稱**：AIoT Data Analytics — DIC2（Interactive Machine Learning Lab）
- **GitHub 儲存庫**：https://github.com/sam052003/AIoT_DA_DIC2
- **公開展示網址（GitHub Pages Live Demo）**：https://sam052003.github.io/AIoT_DA_DIC2/
  - **線上部署與驗證狀態**：**已部署並完成實機驗證通過（`2026-12-20`）**
  - **GitHub Pages Deployment Run #2**：https://github.com/sam052003/AIoT_DA_DIC2/actions/runs/50515791968
  - **線上瀏覽器實測結果**：直接於 `https://sam052003.github.io/AIoT_DA_DIC2/` 執行 Headless Chrome 驗證，全部資源回傳 HTTP 200（含 `index.html`、`style.css`、`app.js`、`data/registry.json`、`data/startups.json`、`data/energy_efficiency.json` 與 `Chart.js` CDN），**0 Console 錯誤、0 失敗網路請求**；Problem 1 / Problem 2 雙向切換、6 種方法與全部比較、滑桿與手動勾選（Problem 1 啟用／Problem 2 停用）、Exhaustive `k = 1..4` 上限、Baseline 降秩警告、物理約束提醒、即時預測與 95% 預測區間、重設功能，以及桌面（`1400×1000`）與手機（`390×844`）零水平溢出皆驗證通過。
- **建議最終繳交主題**：**Problem 2 — Building Energy Efficiency（建築物能源效率與供暖負載預測）**

---

## 2. 雙題目概要與主繳交主題說明

### Problem 1 — 50 Startups Profit Prediction（流程建立題）
- **資料集**：50 筆觀測值（訓練 40 / 保留測試 10），預測 `Profit`（USD），4 個原始特徵編碼為 5 個特徵（31 組非空子集合，支援全子集合手動勾選）。
- **CV 推薦模型**：**Lasso (L1)**（`k = 3`：`R&D Spend`, `Administration`, `Marketing Spend`）
  - Nested / Outer 5-fold CV RMSE：`9,495.81 ± 3,174.76 USD`（Fixed-Subset CV RMSE：`9,104.68 ± 3,345.09 USD`）
  - 保留測試集：RMSE `8,995.91 USD`、MAE `6,979.15 USD`、R² `0.9001`

### Problem 2 — Building Energy Efficiency（建議最終繳交主題）
- **資料集**：UCI #242（Tsanas & Xifara, 2012），768 筆觀測值（訓練 614 / 保留測試 154），預測 `Heating Load (Y1)`（`kWh/m²`），明確排除 `Cooling Load (Y2)`；8 個原始特徵編碼為 14 個特徵。
- **選擇作為主要繳交主題之理由**：
  1. 直接展示從 Problem 1 萃取之 Antigravity Workspace Skill（`interactive-ml`）的**跨題目真實重用**，無需複製 Python 管線或前端網頁。
  2. 同時涵蓋真實資料工程挑戰：大特徵空間 Exhaustive Search 透明上限（`k = 1..4` 共 1,470 個不重複候選子集合）、停用未計算之手動組合、完全共線性降秩防護（`Surface Area = Wall Area + 2 × Roof Area`），以及設定檔驅動之物理幾何約束提醒。
- **CV 推薦模型**：**RFE (Recursive Feature Elimination)**（`k = 10`，排除 `Wall Area` 與 3 個 `Orientation` dummy）
  - Nested / Outer 5-fold CV RMSE：`2.8178 ± 0.1376 kWh/m²`（Fixed-Subset CV RMSE：`2.8178 ± 0.1376 kWh/m²`）
  - 保留測試集：RMSE `2.8638 kWh/m²`、MAE `2.0513 kWh/m²`、R² `0.9213`
  - **統計提醒**：排除 `Wall Area` 解除完全降秩使 VIF 與 95% PI 可計算，但剩餘幾何特徵間仍存在高度非完全多重共線性（如 `Relative Compactness` VIF `105.05`、`Surface Area` VIF `112.37`），且 OLS 推論與 95% PI 均以模型假設為前提且未進行選擇後推論校正。

---

## 3. Skill 重用與佐證文件連結

- **Workspace Skill 定義**：[.agents/skills/interactive-ml/SKILL.md](../.agents/skills/interactive-ml/SKILL.md)
- **可重用設定檔範本**：[.agents/skills/interactive-ml/templates/problem_config.json](../.agents/skills/interactive-ml/templates/problem_config.json)
- **Problem 1 / Problem 2 設定檔**：[configs/startups.json](../configs/startups.json)、[configs/energy_efficiency.json](../configs/energy_efficiency.json)
- **實際 Skill 驗證（W2）與重用（W3）執行紀錄**：[docs/skill_execution.md](skill_execution.md)
- **GitHub Pages 自動部署設定**：[.github/workflows/pages.yml](../.github/workflows/pages.yml)

---

## 4. 實機網站截圖連結

- Problem 1 總覽與特徵選擇：[docs/screenshots/problem-01-startups.png](screenshots/problem-01-startups.png)
- Problem 2 總覽與模型比較：[docs/screenshots/problem-02-energy-efficiency.png](screenshots/problem-02-energy-efficiency.png)
- Problem 2 互動式即時預測：[docs/screenshots/interactive-prediction.png](screenshots/interactive-prediction.png)
- 手機版響應式預覽（390px）：[docs/screenshots/mobile-preview.png](screenshots/mobile-preview.png)

---

## 5. 最終繳交檢核清單（Remaining Actions）

1. [x] **GitHub 儲存庫設定**：已於 `Settings → Pages` 啟用 `GitHub Actions` 部署來源。
2. [x] **審查與合併 PR #5**：已 Squash Merge 至 `main`（`d23f1b339cb6fe4b4e340635d7537e12c226ab83`）。
3. [x] **確認部署成功**：GitHub Actions [Deployment Run #2](https://github.com/sam052003/AIoT_DA_DIC2/actions/runs/50515791968) 執行成功。
4. [x] **驗證線上公開網址**：已於 `2026-12-20` 直接實測 `https://sam052003.github.io/AIoT_DA_DIC2/`，雙題目、圖表、即時預測、約束／降秩警告、桌面與手機版面皆通過，0 錯誤。
5. [ ] **正式繳交作業（待學生執行）**：由學生本人於課程平台提交 GitHub 儲存庫網址、公開 Demo 網址與選定主題說明（Problem 2 — Building Energy Efficiency）。
