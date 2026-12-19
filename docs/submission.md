# AIoT-DA DIC2 最終繳交摘要（Submission Preparation）

> **繳交狀態**：準備完成，尚未繳交（待 PR #5 合併至 `main` 並完成 GitHub Pages 線上公開網址驗證後，由學生正式繳交）。

---

## 1. 基本資訊

- **作業名稱**：AIoT Data Analytics — DIC2（Interactive Machine Learning Lab）
- **GitHub 儲存庫**：https://github.com/sam052003/AIoT_DA_DIC2
- **預期公開展示網址（GitHub Pages）**：https://sam052003.github.io/AIoT_DA_DIC2/
  - **線上驗證狀態**：**尚未上線驗證（Pending Deployment）**。已建立 `.github/workflows/pages.yml` 並於本機模擬 `/AIoT_DA_DIC2/` 子路徑驗證通過；需於 GitHub 啟用 Pages 並合併 PR #5 後進行實際公開網址驗證。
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

## 5. 最終繳交前待辦事項（Remaining Actions）

1. [ ] **GitHub 儲存庫設定**：前往 `Settings → Pages → Build and deployment → Source`，選擇 **`GitHub Actions`**。
2. [ ] **審查與合併 PR #5**：待 ChatGPT 完成 W4 PR 審查後，將 `feat/w4-deployment-submission` 合併至 `main`。
3. [ ] **確認部署成功**：於 GitHub Actions 確認 `Deploy Static Website to GitHub Pages` 執行成功。
4. [ ] **驗證線上公開網址**：實際開啟 `https://sam052003.github.io/AIoT_DA_DIC2/` 檢查雙題目切換、圖表、即時預測、行動版排版與 Console 零錯誤，再更新 `README.md` 與本文件之驗證狀態。
5. [ ] **正式繳交作業**：於課程平台提交 GitHub 儲存庫網址、公開 Demo 網址與選定主題說明（Problem 2 — Building Energy Efficiency）。
