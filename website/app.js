/* Interactive Machine Learning Lab — Static-First Client Dashboard
 * All model parameters, CV scores, and diagnostics are precomputed offline in Python.
 * Browser-side JavaScript only renders exported artifacts and computes linear predictions.
 */
'use strict';

/**
 * Build the full encoded feature vector matching Python's CategoricalEncoder.
 * Exported for automated Python/JS consistency verification in Node.js.
 */
function buildRawFeatureVector(encodedFeatures, rawInputs) {
  return encodedFeatures.map((spec) => {
    if (spec.kind === 'numerical') {
      const num = Number(rawInputs[spec.source_column]);
      return Number.isFinite(num) ? num : 0;
    }
    return String(rawInputs[spec.source_column]) === String(spec.category_value) ? 1 : 0;
  });
}

/**
 * Compute linear prediction and 95% prediction interval from exported OLS params.
 * Exact mirror of src/modeling.py::predict_from_exported_model.
 */
function computePrediction(model, encodedFeatures, rawInputs) {
  const fullVec = buildRawFeatureVector(encodedFeatures, rawInputs);
  const xVec = [1, ...model.indices.map((idx) => fullVec[idx])];
  const params = model.prediction_params;
  const beta = params.coefficients;

  let pred = 0;
  const terms = [];
  for (let i = 0; i < xVec.length; i += 1) {
    const contribution = xVec[i] * beta[i];
    pred += contribution;
    terms.push({
      label: i === 0 ? '截距項 (Intercept)' : model.feature_labels[i - 1],
      name: i === 0 ? 'Intercept' : model.features[i - 1],
      inputValue: xVec[i],
      coef: beta[i],
      contribution,
    });
  }

  let piLower = null;
  let piUpper = null;
  if (params.pi_valid && Array.isArray(params.covariance)) {
    let varMean = 0;
    for (let i = 0; i < xVec.length; i += 1) {
      for (let j = 0; j < xVec.length; j += 1) {
        varMean += xVec[i] * xVec[j] * params.covariance[i][j];
      }
    }
    const sePred = Math.sqrt(Math.max(0, varMean + params.mse_resid));
    const margin = params.t95 * sePred;
    piLower = pred - margin;
    piUpper = pred + margin;
  }

  return {
    prediction: pred,
    pi_valid: Boolean(params.pi_valid),
    pi_lower: piLower,
    pi_upper: piUpper,
    terms,
  };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { buildRawFeatureVector, computePrediction };
}

if (typeof window !== 'undefined' && typeof document !== 'undefined') {
  const ALGO_COLORS = {
    lasso: '#1d4ed8',
    elasticnet: '#0f766e',
    rfe: '#d97706',
    sfs: '#7c3aed',
    exhaustive: '#dc2626',
    baseline: '#475569',
  };

  const state = {
    registry: null,
    data: null,
    selectedAlgo: 'lasso', // algorithm id or 'all'
    selectedK: 3,
    mode: 'algorithm', // 'algorithm' | 'manual'
    manualIndices: [],
    rawInputs: {},
    charts: {
      rmseK: null,
      r2K: null,
      actualPred: null,
      residuals: null,
    },
    toastTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function fmt(value, digits = 2) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) {
      return '—';
    }
    return new Intl.NumberFormat('en-US', {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }).format(Number(value));
  }

  function fmtUnit(value, unit, digits = 2) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    const num = fmt(value, digits);
    if (unit === 'USD') return `$${num}`;
    return unit ? `${num} ${unit}` : num;
  }

  function fmtPValue(p) {
    if (p === null || p === undefined || !Number.isFinite(Number(p))) return '不可計算';
    if (p < 0.0001) return '< 0.0001';
    return Number(p).toFixed(4);
  }

  function showToast(message) {
    const el = $('toast');
    if (!el) return;
    el.textContent = message;
    el.hidden = false;
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      el.hidden = true;
    }, 2800);
  }

  function getActiveSubsetKey() {
    const data = state.data;
    if (state.mode === 'manual') {
      return [...state.manualIndices].sort((a, b) => a - b).join('-');
    }
    const algoKey = state.selectedAlgo === 'all' ? data.recommended.method_id : state.selectedAlgo;
    const prog = data.progressions[algoKey] || [];
    const match = prog.find((item) => item.k === state.selectedK) || prog[prog.length - 1];
    return match ? match.subset_key : data.recommended.subset_key;
  }

  function getActiveModel() {
    const key = getActiveSubsetKey();
    return state.data.models[key] || state.data.models[state.data.recommended.subset_key];
  }

  function initDefaultInputs() {
    const controls = state.data.input_controls;
    const inputs = {};
    controls.numerical.forEach((c) => {
      inputs[c.column] = c.default_value;
    });
    controls.categorical.forEach((c) => {
      inputs[c.column] = c.default_value;
    });
    state.rawInputs = inputs;
  }

  function loadRecommendedSelection() {
    const rec = state.data.recommended;
    state.mode = 'algorithm';
    state.selectedAlgo = rec.method_id;
    state.selectedK = rec.n_features;
    state.manualIndices = [...state.data.models[rec.subset_key].indices];
  }

  function renderOverview() {
    const { meta, recommended, input_controls: controls } = state.data;
    const unit = meta.target.unit || '';

    $('problem-badge').textContent = (meta.problem_number || meta.problem_id).toUpperCase().replace('_', ' ');
    $('split-badge').textContent = `${Math.round((1 - meta.test_size) * 100)} / ${Math.round(meta.test_size * 100)} Split · Seed ${meta.random_state} · ${meta.cv_folds}-fold CV`;
    $('problem-title').textContent = meta.title;
    $('problem-subtitle').textContent = meta.subtitle;
    $('problem-description').textContent = meta.description;

    $('meta-total').textContent = `${meta.n_total} 筆`;
    $('meta-split').textContent = `訓練 ${meta.n_train} / 測試 ${meta.n_test}`;
    $('meta-target').textContent = meta.target.label;
    $('meta-features-count').textContent = `${meta.n_raw_features} 原始 → ${meta.n_encoded_features} 編碼`;

    const tags = [
      ...controls.numerical.map((n) => `<span class="meta-tag">數值 · ${n.short_label}</span>`),
      ...controls.categorical.map((c) => `<span class="meta-tag">類別 · ${c.short_label}（基準：${c.reference_category}）</span>`),
    ];
    $('meta-input-tags').innerHTML = tags.join('');

    $('rec-summary-text').textContent = `${recommended.method_name}（k = ${recommended.n_features}）：${recommended.selected_features.join('、')}`;
    $('rec-criterion').textContent = `挑選依據：${recommended.selection_criterion}`;

    $('kpi-cv-rmse').textContent = fmtUnit(recommended.outer_cv_rmse_mean, unit);
    $('kpi-cv-std').textContent = `Nested / Outer 5-fold CV ± ${fmt(recommended.outer_cv_rmse_std)}（每折內重新選模）`;
    $('kpi-test-rmse').textContent = fmtUnit(recommended.test_rmse, unit);
    $('kpi-test-mae').textContent = fmtUnit(recommended.test_mae, unit);
    $('kpi-test-r2').textContent = fmt(recommended.test_r2, 4);
  }

  function renderAlgoControls() {
    const { methods, encoded_features: encoded, capabilities } = state.data;
    const tabsEl = $('algo-tabs');

    const algoButtons = methods
      .map(
        (m) => `<button type="button" class="algo-btn ${state.mode === 'algorithm' && state.selectedAlgo === m.id ? 'active' : ''}" data-algo="${m.id}" role="tab" aria-selected="${state.mode === 'algorithm' && state.selectedAlgo === m.id}">${m.short_name}</button>`
      )
      .join('');

    const compareBtn = `<button type="button" class="algo-btn compare-btn ${state.mode === 'algorithm' && state.selectedAlgo === 'all' ? 'active' : ''}" data-algo="all" role="tab" aria-selected="${state.mode === 'algorithm' && state.selectedAlgo === 'all'}">全部演算法比較</button>`;
    tabsEl.innerHTML = algoButtons + compareBtn;

    const slider = $('k-slider');
    const p = encoded.length;
    const isBaseline = state.mode === 'algorithm' && state.selectedAlgo === 'baseline';
    const isExhCapped =
      state.mode === 'algorithm' &&
      state.selectedAlgo === 'exhaustive' &&
      capabilities.exhaustive_meta.capped;

    const maxK = isExhCapped ? capabilities.exhaustive_meta.max_k_evaluated : p;
    slider.min = isBaseline ? String(p) : '1';
    slider.max = String(maxK);
    if (state.selectedK > maxK) state.selectedK = maxK;
    if (isBaseline) state.selectedK = p;
    slider.value = String(state.selectedK);
    slider.disabled = isBaseline || state.mode === 'manual';

    $('k-display').textContent = `k = ${getActiveModel().n_features}`;
    const tickValues = [];
    for (let k = Number(slider.min); k <= Number(slider.max); k += 1) {
      tickValues.push(`<span>${k}</span>`);
    }
    $('k-ticks').innerHTML = tickValues.join('');

    if (state.mode === 'manual') {
      $('k-helper').textContent = '目前為手動子集合模式；點選上方演算法按鈕可回到特徵數進程模式。';
    } else if (isBaseline) {
      $('k-helper').textContent = `Baseline 固定保留全部 ${p} 個編碼後特徵。`;
    } else if (isExhCapped) {
      $('k-helper').textContent = capabilities.exhaustive_meta.note;
    } else if (state.selectedAlgo === 'all') {
      $('k-helper').textContent = `圖表同時比較全部演算法；下方模型分析顯示推薦方法（${state.data.recommended.method_name}）在 k = ${state.selectedK} 之模型。`;
    } else {
      $('k-helper').textContent = `拖曳滑桿觀察不同特徵數 k = 1..${maxK} 之真實 OLS 模型表現。`;
    }

    const activeModel = getActiveModel();
    $('subset-mode-tag').textContent = state.mode === 'manual' ? '手動自訂子集合' : '演算法自動對應';

    const manualAllowed = capabilities.manual_subset_supported;
    $('manual-checkboxes').innerHTML = encoded
      .map((spec, idx) => {
        const checked = activeModel.indices.includes(idx);
        return `
          <label class="feature-check ${checked ? 'checked' : ''} ${!manualAllowed ? 'disabled' : ''}">
            <input type="checkbox" value="${idx}" ${checked ? 'checked' : ''} ${!manualAllowed ? 'disabled' : ''} />
            <span>
              <strong>${spec.short_label}</strong>
              <small>${spec.name}</small>
            </span>
          </label>
        `;
      })
      .join('');

    $('manual-helper').textContent = manualAllowed
      ? `支援全部 ${capabilities.n_exported_models} 個非空特徵子集合（2^${p} − 1），皆由 Python 預先擬合匯出。`
      : `因編碼後特徵數為 ${p}，僅載入已預先計算之 ${capabilities.n_exported_models} 個模型子集合，不以估算值模擬未訓練組合。`;
  }

  function renderActiveModelBar() {
    const model = getActiveModel();
    const unit = state.data.meta.target.unit || '';
    const algoMeta = state.data.methods.find((m) => m.id === state.selectedAlgo);

    let titleText;
    if (state.mode === 'manual') {
      titleText = `手動子集合（k = ${model.n_features}）`;
    } else if (state.selectedAlgo === 'all') {
      titleText = `全部比較模式 · 檢視 ${state.data.recommended.method_name}（k = ${model.n_features}）`;
    } else {
      titleText = `${algoMeta ? algoMeta.name : state.selectedAlgo}（k = ${model.n_features}）`;
    }

    $('active-model-title').textContent = titleText;
    $('active-feature-chips').innerHTML = model.features
      .map((f) => `<span class="chip">${f}</span>`)
      .join('');

    $('active-cv-rmse').textContent = fmtUnit(model.metrics.fixed_cv_rmse, unit);
    $('active-test-rmse').textContent = fmtUnit(model.metrics.test_rmse, unit);
    $('active-test-mae').textContent = fmtUnit(model.metrics.test_mae, unit);
    $('active-test-r2').textContent = fmt(model.metrics.test_r2, 4);
  }

  function renderMethodComparisonTable() {
    const { methods, recommended, capabilities, meta } = state.data;
    const unit = meta.target.unit || '';
    const activeKey = getActiveModel().subset_key;

    $('exhaustive-note').textContent = capabilities.exhaustive_meta.note;

    $('method-comparison-tbody').innerHTML = methods
      .map((m) => {
        const isRec = m.id === recommended.method_id;
        const isSelected = state.mode === 'algorithm' && state.selectedAlgo === m.id && m.subset_key === activeKey;
        return `
          <tr class="${isSelected ? 'row-active' : ''}">
            <td>
              <strong>${m.name}</strong>
              ${isRec ? '<span class="badge-rec">CV 推薦</span>' : ''}
            </td>
            <td class="num">${m.n_features}</td>
            <td class="wrap-cell">${m.selected_features.join('、')}</td>
            <td class="num">${fmtUnit(m.outer_cv_rmse_mean, unit)} ± ${fmt(m.outer_cv_rmse_std)}</td>
            <td class="num">${fmtUnit(m.test_rmse, unit)}</td>
            <td class="num">${fmtUnit(m.test_mae, unit)}</td>
            <td class="num">${fmt(m.test_r2, 4)}</td>
            <td>
              <button type="button" class="btn btn-secondary btn-mini" data-load-method="${m.id}" data-load-k="${m.n_features}">
                載入
              </button>
            </td>
          </tr>
        `;
      })
      .join('');
  }

  function destroyChart(key) {
    if (state.charts[key]) {
      state.charts[key].destroy();
      state.charts[key] = null;
    }
  }

  function renderProgressionCharts() {
    if (typeof Chart === 'undefined') return;
    const { progressions, methods, encoded_features: encoded } = state.data;
    const p = encoded.length;
    const labels = Array.from({ length: p }, (_, i) => `k = ${i + 1}`);
    const compareAll = state.mode === 'algorithm' && state.selectedAlgo === 'all';
    const focusAlgo =
      state.mode === 'manual' || state.selectedAlgo === 'all'
        ? state.data.recommended.method_id
        : state.selectedAlgo;

    const buildSeries = (metricCv, metricTest) => {
      if (compareAll) {
        return methods.map((m) => {
          const rows = progressions[m.id] || [];
          const byK = new Map(rows.map((r) => [r.k, r[metricCv]]));
          const color = ALGO_COLORS[m.id] || '#334155';
          const isBaseline = m.id === 'baseline';
          return {
            label: `${m.short_name} (Nested CV)`,
            data: Array.from({ length: p }, (_, i) => (byK.has(i + 1) ? byK.get(i + 1) : null)),
            borderColor: color,
            backgroundColor: color,
            borderWidth: isBaseline ? 0 : 2.5,
            pointRadius: isBaseline ? 7 : 4,
            pointStyle: isBaseline ? 'rectRot' : 'circle',
            tension: 0.18,
            spanGaps: false,
          };
        });
      }

      const rows = progressions[focusAlgo] || [];
      const byK = new Map(rows.map((r) => [r.k, r]));
      const color = ALGO_COLORS[focusAlgo] || '#1d4ed8';
      const activeK = getActiveModel().n_features;

      return [
        {
          label: 'Nested / Outer 5-fold CV（每折重選）',
          data: Array.from({ length: p }, (_, i) => (byK.has(i + 1) ? byK.get(i + 1)[metricCv] : null)),
          borderColor: color,
          backgroundColor: color,
          borderWidth: 2.5,
          pointRadius: Array.from({ length: p }, (_, i) => (i + 1 === activeK ? 7 : 4)),
          tension: 0.18,
        },
        {
          label: '保留測試集（參考）',
          data: Array.from({ length: p }, (_, i) => (byK.has(i + 1) ? byK.get(i + 1)[metricTest] : null)),
          borderColor: '#0f766e',
          backgroundColor: '#0f766e',
          borderWidth: 2,
          borderDash: [6, 4],
          pointRadius: Array.from({ length: p }, (_, i) => (i + 1 === activeK ? 6 : 3.5)),
          tension: 0.18,
        },
      ];
    };

    const badgeText = compareAll
      ? '全部演算法 Nested CV 比較'
      : `${methods.find((m) => m.id === focusAlgo)?.short_name || focusAlgo} · Nested CV`;
    $('rmse-chart-badge').textContent = badgeText;
    $('r2-chart-badge').textContent = badgeText;

    const subPrefix = compareAll
      ? '各演算法 Nested / Outer 5-fold CV（每折內重新選模）比較'
      : 'Nested / Outer 5-fold CV（每折內重新選模，實線）與測試集（參考，虛線）';
    $('rmse-chart-sub').textContent = subPrefix;
    $('r2-chart-sub').textContent = subPrefix;

    destroyChart('rmseK');
    state.charts.rmseK = new Chart($('chart-rmse-k'), {
      type: 'line',
      data: {
        labels,
        datasets: buildSeries('outer_cv_rmse', 'test_rmse'),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { position: 'bottom' },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${fmt(ctx.parsed.y, 2)}`,
            },
          },
        },
        scales: {
          y: { title: { display: true, text: 'RMSE（越低越好）' } },
        },
      },
    });

    destroyChart('r2K');
    state.charts.r2K = new Chart($('chart-r2-k'), {
      type: 'line',
      data: {
        labels,
        datasets: buildSeries('outer_cv_r2', 'test_r2'),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { position: 'bottom' },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${fmt(ctx.parsed.y, 4)}`,
            },
          },
        },
        scales: {
          y: { title: { display: true, text: 'R²（越高越好）' } },
        },
      },
    });
  }

  function renderModelAnalysis() {
    const model = getActiveModel();
    const unit = state.data.meta.target.unit || '';

    const warnEl = $('rank-warning');
    if (model.rank_deficient && model.diagnostics_note) {
      warnEl.textContent = model.diagnostics_note;
      warnEl.hidden = false;
    } else {
      warnEl.hidden = true;
    }

    $('analysis-feature-chips').innerHTML = model.features
      .map((f) => `<span class="chip">${f}</span>`)
      .join('');
    $('regression-equation').textContent = model.equation;

    $('equation-stats').innerHTML = `
      <span>訓練集 R²：<strong>${fmt(model.metrics.train_r2, 4)}</strong></span>
      <span>Adjusted R²：<strong>${fmt(model.metrics.adjusted_r2, 4)}</strong></span>
      <span>Fixed-Subset CV RMSE（固定組合）：<strong>${fmtUnit(model.metrics.fixed_cv_rmse, unit)}</strong></span>
      <span>測試集 RMSE：<strong>${fmtUnit(model.metrics.test_rmse, unit)}</strong></span>
      <span>測試集 R²：<strong>${fmt(model.metrics.test_r2, 4)}</strong></span>
    `;

    $('coef-tbody').innerHTML = model.coefficients
      .map((c) => {
        const isConst = c.name === 'const';
        let vifHtml = '—';
        if (!isConst) {
          if (c.vif === null) {
            vifHtml = '<span class="vif-high">不可計算</span>';
          } else {
            const cls = c.vif >= 10 ? 'vif-high' : c.vif >= 5 ? 'vif-warn' : 'vif-ok';
            vifHtml = `<span class="${cls}">${fmt(c.vif, 2)}</span>`;
          }
        }
        const ciText =
          c.ci_lower !== null && c.ci_upper !== null
            ? `[${fmt(c.ci_lower, 4)}, ${fmt(c.ci_upper, 4)}]`
            : '不可計算';
        return `
          <tr>
            <td><strong>${c.label}</strong></td>
            <td class="num">${fmt(c.coef, 4)}</td>
            <td class="num">${c.se === null ? '不可計算' : fmt(c.se, 4)}</td>
            <td class="num">${c.t_stat === null ? '不可計算' : fmt(c.t_stat, 3)}</td>
            <td class="num">${fmtPValue(c.p_value)}</td>
            <td class="num">${ciText}</td>
            <td class="num">${vifHtml}</td>
          </tr>
        `;
      })
      .join('');

    renderDiagnosticCharts(model);
  }

  function renderDiagnosticCharts(model) {
    if (typeof Chart === 'undefined') return;
    const pts = model.test_points;
    const vals = pts.flatMap((p) => [p.actual, p.predicted]);
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    const pad = (hi - lo) * 0.08 || 1;

    destroyChart('actualPred');
    state.charts.actualPred = new Chart($('chart-actual-pred'), {
      type: 'scatter',
      data: {
        datasets: [
          {
            label: '測試集觀測值',
            data: pts.map((p) => ({ x: p.actual, y: p.predicted, rowId: p.row_id })),
            backgroundColor: '#1d4ed8',
            pointRadius: 6,
          },
          {
            label: '理想預測線 (y = x)',
            type: 'line',
            data: [
              { x: lo - pad, y: lo - pad },
              { x: hi + pad, y: hi + pad },
            ],
            borderColor: '#94a3b8',
            borderDash: [6, 4],
            borderWidth: 2,
            pointRadius: 0,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: 'bottom' },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const raw = ctx.raw;
                if (!raw.rowId) return ctx.dataset.label;
                return `#${raw.rowId}｜實際 ${fmt(raw.x, 2)}｜預測 ${fmt(raw.y, 2)}`;
              },
            },
          },
        },
        scales: {
          x: { title: { display: true, text: `實際 ${state.data.meta.target.column}` } },
          y: { title: { display: true, text: `預測 ${state.data.meta.target.column}` } },
        },
      },
    });

    const predVals = pts.map((p) => p.predicted);
    const xMin = Math.min(...predVals);
    const xMax = Math.max(...predVals);
    const xPad = (xMax - xMin) * 0.08 || 1;

    destroyChart('residuals');
    state.charts.residuals = new Chart($('chart-residuals'), {
      type: 'scatter',
      data: {
        datasets: [
          {
            label: '測試集殘差 (實際 − 預測)',
            data: pts.map((p) => ({ x: p.predicted, y: p.residual, rowId: p.row_id })),
            backgroundColor: '#0f766e',
            pointRadius: 6,
          },
          {
            label: '零殘差基準線 (e = 0)',
            type: 'line',
            data: [
              { x: xMin - xPad, y: 0 },
              { x: xMax + xPad, y: 0 },
            ],
            borderColor: '#dc2626',
            borderDash: [6, 4],
            borderWidth: 2,
            pointRadius: 0,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: 'bottom' },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const raw = ctx.raw;
                if (!raw.rowId) return ctx.dataset.label;
                return `#${raw.rowId}｜預測 ${fmt(raw.x, 2)}｜殘差 ${fmt(raw.y, 2)}`;
              },
            },
          },
        },
        scales: {
          x: { title: { display: true, text: `預測 ${state.data.meta.target.column}` } },
          y: { title: { display: true, text: '殘差 (Actual − Predicted)' } },
        },
      },
    });
  }

  function renderPredictionControls() {
    const { numerical, categorical } = state.data.input_controls;

    $('numerical-inputs').innerHTML = numerical
      .map((ctrl, idx) => {
        const stepStr = String(ctrl.step);
        const boundDigits = stepStr.includes('.') ? stepStr.split('.')[1].length : 0;
        return `
          <div class="input-row" id="num-row-${idx}" data-source-col="${ctrl.column}">
            <div class="input-row-top">
              <label for="num-input-${idx}">
                ${ctrl.label}
                <span class="inactive-note" id="num-inactive-${idx}" hidden>（未納入目前模型）</span>
              </label>
              <input
                type="number"
                class="num-input-box"
                id="num-input-${idx}"
                data-col="${ctrl.column}"
                min="${ctrl.min}"
                max="${ctrl.max}"
                step="${ctrl.step}"
                value="${state.rawInputs[ctrl.column]}"
              />
            </div>
            <input
              type="range"
              id="num-slider-${idx}"
              aria-label="${ctrl.label}滑桿"
              data-col="${ctrl.column}"
              min="${ctrl.min}"
              max="${ctrl.max}"
              step="${ctrl.step}"
              value="${state.rawInputs[ctrl.column]}"
            />
            <div class="range-bounds">
              <span>${fmt(ctrl.min, boundDigits)}</span>
              <span>訓練範圍：${fmt(ctrl.train_min, boundDigits)} – ${fmt(ctrl.train_max, boundDigits)}</span>
              <span>${fmt(ctrl.max, boundDigits)}</span>
            </div>
          </div>
        `;
      })
      .join('');

    $('categorical-inputs').innerHTML = categorical
      .map(
        (ctrl, idx) => `
          <div class="input-row" id="cat-row-${idx}" data-source-col="${ctrl.column}">
            <div class="input-row-top">
              <label for="cat-select-${idx}">
                ${ctrl.label}
                <span class="inactive-note" id="cat-inactive-${idx}" hidden>（未納入目前模型）</span>
              </label>
            </div>
            <select class="select-input-box" id="cat-select-${idx}" data-col="${ctrl.column}">
              ${ctrl.options
                .map(
                  (opt) =>
                    `<option value="${opt.value}" ${String(state.rawInputs[ctrl.column]) === String(opt.value) ? 'selected' : ''}>${opt.label}</option>`
                )
                .join('')}
            </select>
          </div>
        `
      )
      .join('');

    numerical.forEach((ctrl, idx) => {
      const numEl = $(`num-input-${idx}`);
      const sliderEl = $(`num-slider-${idx}`);

      sliderEl.addEventListener('input', (e) => {
        const val = Number(e.target.value);
        state.rawInputs[ctrl.column] = val;
        numEl.value = String(val);
        updatePredictionOutput();
      });

      numEl.addEventListener('input', (e) => {
        const val = Number(e.target.value);
        if (e.target.value === '' || !Number.isFinite(val)) return;
        state.rawInputs[ctrl.column] = val;
        sliderEl.value = String(Math.min(ctrl.max, Math.max(ctrl.min, val)));
        updatePredictionOutput();
      });
    });

    categorical.forEach((ctrl, idx) => {
      $(`cat-select-${idx}`).addEventListener('change', (e) => {
        state.rawInputs[ctrl.column] = e.target.value;
        updatePredictionOutput();
      });
    });
  }

  function updatePredictionOutput() {
    const model = getActiveModel();
    const { encoded_features: encoded, input_controls: controls, meta } = state.data;
    const unit = meta.target.unit || '';

    const activeSourceCols = new Set(model.indices.map((i) => encoded[i].source_column));

    controls.numerical.forEach((ctrl, idx) => {
      const active = activeSourceCols.has(ctrl.column);
      $(`num-row-${idx}`).classList.toggle('inactive-input', !active);
      $(`num-inactive-${idx}`).hidden = active;
    });

    controls.categorical.forEach((ctrl, idx) => {
      const active = activeSourceCols.has(ctrl.column);
      $(`cat-row-${idx}`).classList.toggle('inactive-input', !active);
      $(`cat-inactive-${idx}`).hidden = active;
    });

    const result = computePrediction(model, encoded, state.rawInputs);
    $('pred-target-label').textContent = `預測 ${meta.target.label}`;
    $('pred-value').textContent = fmtUnit(result.prediction, unit);

    if (result.pi_valid && result.pi_lower !== null && result.pi_upper !== null) {
      $('pred-interval').textContent = `${fmtUnit(result.pi_lower, unit)} ～ ${fmtUnit(result.pi_upper, unit)}`;
      $('pred-pi-note').textContent = `依訓練集 OLS 共變異數矩陣與殘差變異數（df = ${model.prediction_params.df_resid}）計算。`;
    } else {
      $('pred-interval').textContent = '不可計算';
      $('pred-pi-note').textContent = '目前模型存在完全共線性（rank-deficient）或自由度不足：上方僅為點預測值，無法提供有效的 95% 預測區間與係數統計推論。';
    }

    const extrapolated = controls.numerical.filter((ctrl) => {
      if (!activeSourceCols.has(ctrl.column)) return false;
      const val = Number(state.rawInputs[ctrl.column]);
      return val < ctrl.train_min || val > ctrl.train_max;
    });
    const warnEl = $('extrapolation-warning');
    if (extrapolated.length > 0) {
      warnEl.textContent = `提醒：${extrapolated.map((c) => c.short_label).join('、')} 超出訓練資料觀測範圍，屬外推預測，誤差可能放大。`;
      warnEl.hidden = false;
    } else {
      warnEl.hidden = true;
    }

    const constraintEl = $('constraint-warning');
    if (constraintEl) {
      const violated = (controls.constraints || []).filter((rule) => {
        if (rule.type === 'linear_equality') {
          const lhs = Number(state.rawInputs[rule.lhs]);
          const rhs = (rule.terms || []).reduce(
            (sum, term) => sum + Number(term.coef) * Number(state.rawInputs[term.column]),
            0
          );
          const tol = Number(rule.tolerance ?? 1e-6);
          return Number.isFinite(lhs) && Number.isFinite(rhs) && Math.abs(lhs - rhs) > tol;
        }
        if (rule.type === 'zero_category_coupling') {
          const numVal = Number(state.rawInputs[rule.numeric_column]);
          const catVal = String(state.rawInputs[rule.categorical_column]);
          const isZeroNum = Math.abs(numVal) < 1e-12;
          const isZeroCat = catVal === String(rule.zero_category);
          return isZeroNum !== isZeroCat;
        }
        return false;
      });
      if (violated.length > 0) {
        constraintEl.textContent = violated.map((r) => r.message).join(' ');
        constraintEl.hidden = false;
      } else {
        constraintEl.hidden = true;
      }
    }

    $('pred-terms-list').innerHTML = result.terms
      .map(
        (t) =>
          `<li><span>${t.label}（${fmt(t.coef, 4)} × ${fmt(t.inputValue, 2)}）</span><span>${t.contribution >= 0 ? '+' : ''}${fmt(t.contribution, 2)}</span></li>`
      )
      .join('');
  }

  function renderMethodology() {
    const { methods, meta } = state.data;
    $('methodology-algo-list').innerHTML = methods
      .map((m) => `<li><strong>${m.name}（${m.category}）</strong>：${m.description}</li>`)
      .join('');

    const link = $('methodology-source-link');
    link.textContent = meta.data_source_label || meta.data_source_url;
    link.href = meta.data_source_url || '#';

    $('methodology-split-info').innerHTML = `<strong>切分與驗證設定：</strong>共 ${meta.n_total} 筆資料，以 <code>random_state = ${meta.random_state}</code> 切分為訓練集 ${meta.n_train} 筆（${Math.round((1 - meta.test_size) * 100)}%）與保留測試集 ${meta.n_test} 筆（${Math.round(meta.test_size * 100)}%）。方法比較與推薦採用 <strong>Nested / Outer ${meta.cv_folds}-fold CV</strong>（每折內獨立執行前處理與特徵選擇）；個別模型檢視則另行提供固定組合之 <strong>Fixed-Subset ${meta.cv_folds}-fold CV</strong>（僅重訓 OLS）。`;

    $('methodology-limitations').innerHTML = (meta.limitations || [])
      .map((item) => `<li>${item}</li>`)
      .join('');
  }

  function renderAll() {
    renderAlgoControls();
    renderActiveModelBar();
    renderMethodComparisonTable();
    renderProgressionCharts();
    renderModelAnalysis();
    updatePredictionOutput();
  }

  function bindEvents() {
    $('problem-select').addEventListener('change', (e) => {
      loadProblem(e.target.value);
    });

    $('btn-load-recommended').addEventListener('click', () => {
      loadRecommendedSelection();
      renderAll();
      showToast(`已套用訓練集 CV 推薦模型：${state.data.recommended.method_name}`);
    });

    $('algo-tabs').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-algo]');
      if (!btn) return;
      const algo = btn.dataset.algo;
      state.mode = 'algorithm';
      state.selectedAlgo = algo;
      if (algo === 'baseline') {
        state.selectedK = state.data.encoded_features.length;
      } else if (algo === 'all') {
        state.selectedK = state.data.recommended.n_features;
      } else {
        const method = state.data.methods.find((m) => m.id === algo);
        if (method) state.selectedK = method.n_features;
      }
      renderAll();
    });

    $('k-slider').addEventListener('input', (e) => {
      state.mode = 'algorithm';
      state.selectedK = Number(e.target.value);
      renderAll();
    });

    $('manual-checkboxes').addEventListener('change', (e) => {
      if (!state.data.capabilities.manual_subset_supported) return;
      const checkbox = e.target;
      if (!checkbox.matches('input[type="checkbox"]')) return;
      const checked = [...$('manual-checkboxes').querySelectorAll('input:checked')].map((el) =>
        Number(el.value)
      );
      if (checked.length === 0) {
        checkbox.checked = true;
        showToast('請至少保留一個特徵。');
        return;
      }
      state.mode = 'manual';
      state.manualIndices = checked.sort((a, b) => a - b);
      renderAll();
    });

    $('method-comparison-tbody').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-load-method]');
      if (!btn) return;
      state.mode = 'algorithm';
      state.selectedAlgo = btn.dataset.loadMethod;
      state.selectedK = Number(btn.dataset.loadK);
      renderAll();
      showToast(`已載入 ${btn.dataset.loadMethod.toUpperCase()}（k = ${state.selectedK}）`);
    });

    $('btn-reset-inputs').addEventListener('click', () => {
      initDefaultInputs();
      renderPredictionControls();
      updatePredictionOutput();
      showToast('已重設為預設輸入數值');
    });
  }

  async function loadProblem(problemId) {
    const errEl = $('load-error');
    errEl.hidden = true;
    try {
      const entry = state.registry.problems.find((p) => p.id === problemId) || state.registry.problems[0];
      const res = await fetch(entry.data_file, { cache: 'no-store' });
      if (!res.ok) throw new Error(`HTTP ${res.status} (${entry.data_file})`);
      state.data = await res.json();
      $('problem-select').value = entry.id;

      loadRecommendedSelection();
      initDefaultInputs();
      renderOverview();
      renderPredictionControls();
      renderMethodology();
      renderAll();
    } catch (err) {
      errEl.textContent = `載入模型資料失敗：${err.message}。請確認以本機 HTTP 伺服器開啟 website/ 目錄。`;
      errEl.hidden = false;
    }
  }

  async function bootstrap() {
    bindEvents();
    const errEl = $('load-error');
    try {
      const res = await fetch('data/registry.json', { cache: 'no-store' });
      if (!res.ok) throw new Error(`HTTP ${res.status} (data/registry.json)`);
      state.registry = await res.json();

      $('problem-select').innerHTML = state.registry.problems
        .map((p) => `<option value="${p.id}">${p.title}</option>`)
        .join('');

      await loadProblem(state.registry.default_problem || state.registry.problems[0].id);
    } catch (err) {
      errEl.textContent = `初始化失敗：${err.message}。請執行本機靜態伺服器（如 python -m http.server --directory website）後再瀏覽。`;
      errEl.hidden = false;
    }
  }

  document.addEventListener('DOMContentLoaded', bootstrap);
}
