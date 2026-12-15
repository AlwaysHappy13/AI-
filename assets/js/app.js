/* ============================================================
 * app.js — AI 鉴伪实验室主控
 * 启动即加载预训练模型（869张原图训练，独立测试 97.1%），打开即用。
 * 用户可上传新图片做增量训练，在内置基线数据上继续学习。
 * ============================================================ */
(function () {
  'use strict';

  var state = {
    base: null,          // 预训练模型
    model: null,         // 当前生效模型（初始=base，增量后=新模型）
    baselineMetrics: null,
    metrics: null,
    incremental: false,
    added: { real: [], fake: [] },
    isTraining: false
  };

  function $(id) { return document.getElementById(id); }
  function pct(v) { return (v * 100).toFixed(1) + '%'; }
  /* y: 1=AI生成, 0=真人 */
  function probWith(model, x) {
    var z = model.b;
    for (var j = 0; j < model.n; j++) z += model.w[j] * ((x[j] - model.mean[j]) / model.std[j]);
    return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
  }

  /* -------- 逻辑回归训练（与离线 train_model.js 同构） -------- */
  function sigmoid(z) { return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)); }
  function trainModel(X, y, opts) {
    var n = X[0].length, m = X.length;
    var mean = new Float64Array(n), std = new Float64Array(n), i, j;
    for (j = 0; j < n; j++) {
      var s = 0; for (i = 0; i < m; i++) s += X[i][j]; mean[j] = s / m;
      var v = 0; for (i = 0; i < m; i++) { var d = X[i][j] - mean[j]; v += d * d; } std[j] = Math.sqrt(v / m) || 1;
    }
    var Xn = X.map(function (x) { var o = new Float64Array(n); for (var k = 0; k < n; k++) o[k] = (x[k] - mean[k]) / std[k]; return o; });
    var w = new Float64Array(n), b = 0, lr = opts.lr || 0.05, l2 = opts.l2 === undefined ? 0.0001 : opts.l2, ep = opts.epochs || 800;
    var lossHistory = [];
    for (var e = 0; e < ep; e++) {
      var gw = new Float64Array(n), gb = 0, loss = 0;
      for (i = 0; i < m; i++) {
        var z = b; for (j = 0; j < n; j++) z += w[j] * Xn[i][j];
        var p = sigmoid(z), err = p - y[i];
        loss += -(y[i] * Math.log(p + 1e-12) + (1 - y[i]) * Math.log(1 - p + 1e-12));
        gb += err; for (j = 0; j < n; j++) gw[j] += err * Xn[i][j];
      }
      loss /= m; gb /= m;
      for (j = 0; j < n; j++) { gw[j] = gw[j] / m + l2 * w[j]; w[j] -= lr * gw[j]; }
      b -= lr * gb; loss += 0.5 * l2 * dot(w, w);
      lossHistory.push(loss);
    }
    function dot(a, bb) { var s = 0; for (var q = 0; q < a.length; q++) s += a[q] * bb[q]; return s; }
    function predict(xn) { var z = b; for (var q = 0; q < n; q++) z += w[q] * xn[q]; return sigmoid(z); }
    /* EER 阈值 */
    var bestT = 0.5, bestDiff = Infinity;
    for (var t = 0.05; t <= 0.951; t += 0.01) {
      var fm = 0, fn = 0, nc = 0, nf = 0;
      for (i = 0; i < m; i++) { var pp = predict(Xn[i]); var pr = pp >= t ? 1 : 0; if (y[i] === 1) { nf++; if (!pr) fn++; } else { nc++; if (pr) fm++; } }
      var fmr = nc ? fm / nc : 0, fnmr = nf ? fn / nf : 0, diff = Math.abs(fmr - fnmr);
      if (diff < bestDiff) { bestDiff = diff; bestT = t; }
    }
    function evaluate(Xe, ye) {
      var tp = 0, tn = 0, fp = 0, fn2 = 0;
      for (var q = 0; q < Xe.length; q++) {
        var o = new Float64Array(n); for (var k2 = 0; k2 < n; k2++) o[k2] = (Xe[q][k2] - mean[k2]) / std[k2];
        var pr = predict(o) >= bestT ? 1 : 0;
        if (ye[q] === 1) { if (pr) tp++; else fn2++; } else { if (!pr) tn++; else fp++; }
      }
      var fmr = (fp + tn) ? fp / (fp + tn) : 0, fnmr = (fn2 + tp) ? fn2 / (fn2 + tp) : 0;
      return { accuracy: (tp + tn) / Xe.length, fmr: fmr, fnmr: fnmr, eer: (fmr + fnmr) / 2, tp: tp, tn: tn, fp: fp, fn: fn2 };
    }
    var trainM = evaluate(X, y);
    return {
      n: n, w: Array.from(w), b: b, mean: Array.from(mean), std: Array.from(std), threshold: bestT,
      metrics: trainM, lossHistory: lossHistory,
      predictProb: function (x) { var o = new Float64Array(n); for (var k3 = 0; k3 < n; k3++) o[k3] = (x[k3] - mean[k3]) / std[k3]; return predict(o); }
    };
  }

  /* -------- 终端 -------- */
  function term(text, cls) {
    var out = $('terminal-output'); if (!out) return;
    var span = document.createElement('span'); if (cls) span.className = cls;
    span.textContent = text + '\n'; out.appendChild(span); out.scrollTop = out.scrollHeight;
  }

  /* -------- 指标渲染 -------- */
  function renderMetrics(m, label) {
    $('fmr').textContent = pct(m.fmr); $('fnmr').textContent = pct(m.fnmr);
    $('acc').textContent = pct(m.accuracy); $('eer').textContent = pct(m.eer);
    $('fmr-bar').style.width = (m.fmr * 100) + '%'; $('fnmr-bar').style.width = (m.fnmr * 100) + '%';
    $('acc-bar').style.width = (m.accuracy * 100) + '%'; $('eer-bar').style.width = (m.eer * 100) + '%';
    $('dataset-stat').textContent = label;
  }

  /* -------- 权重可视化 -------- */
  function renderWeights(model) {
    var names = window.FeatureExtractor.FEATURE_NAMES;
    var maxAbs = 0.001, i;
    var weights = [];
    for (i = 0; i < model.n; i++) weights.push(model.w[i] / (model.std[i] || 1));
    weights.forEach(function (w) { maxAbs = Math.max(maxAbs, Math.abs(w)); });
    var pairs = weights.map(function (w, i2) { return { w: w, name: names[i2] || ('F' + i2) }; });
    pairs.sort(function (a, b) { return Math.abs(b.w) - Math.abs(a.w); });
    var html = '';
    pairs.slice(0, 20).forEach(function (p) {
      var width = (Math.abs(p.w) / maxAbs * 50).toFixed(1);
      html += '<div class="weight-row"><span class="w-label" title="' + p.name + '">' + p.name + '</span>' +
        '<span class="weight-track"><i class="weight-fill ' + (p.w >= 0 ? 'pos' : 'neg') + '" style="width:' + width + '%"></i></span>' +
        '<span class="weight-val">' + (p.w >= 0 ? '+' : '') + p.w.toFixed(2) + '</span></div>';
    });
    $('weights-chart').innerHTML = html;
  }

  /* -------- 损失曲线 -------- */
  function drawLoss(history) {
    var cv = $('loss-canvas'); if (!cv) return;
    var ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H); $('loss-empty').hidden = true;
    if (!history || history.length < 2) return;
    ctx.strokeStyle = 'rgba(0,240,255,0.15)'; ctx.lineWidth = 1;
    for (var g = 0; g <= 4; g++) { var gy = 20 + (H - 40) * g / 4; ctx.beginPath(); ctx.moveTo(40, gy); ctx.lineTo(W - 10, gy); ctx.stroke(); }
    var maxL = Math.max.apply(null, history), minL = Math.min.apply(null, history), range = maxL - minL || 1;
    ctx.strokeStyle = '#00f0ff'; ctx.lineWidth = 2; ctx.shadowColor = '#00f0ff'; ctx.shadowBlur = 8; ctx.beginPath();
    history.forEach(function (l, i) {
      var x = 40 + (W - 50) * i / (history.length - 1), y = 20 + (H - 40) * (1 - (l - minL) / range);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke(); ctx.shadowBlur = 0;
    ctx.fillStyle = '#7d8ba3'; ctx.font = '11px monospace';
    ctx.fillText(maxL.toFixed(3), 4, 26); ctx.fillText(minL.toFixed(3), 4, H - 16);
  }

  /* -------- 缩略图 -------- */
  function renderThumbs() {
    var strip = $('thumb-strip'); if (!strip) return;
    strip.innerHTML = '';
    state.added.real.concat(state.added.fake).forEach(function (item, idx) {
      var isFake = idx >= state.added.real.length;
      var url = URL.createObjectURL(item.file);
      var img = document.createElement('img'); img.src = url;
      img.className = 'thumb' + (isFake ? ' fake' : '');
      img.title = (isFake ? 'AI: ' : '真人: ') + item.name;
      img.onload = function () { URL.revokeObjectURL(url); };
      strip.appendChild(img);
    });
  }

  function updateCounts() {
    if ($('real-count')) $('real-count').textContent = state.added.real.length + ' 张新增';
    if ($('fake-count')) $('fake-count').textContent = state.added.fake.length + ' 张新增';
    var can = state.added.real.length > 0 || state.added.fake.length > 0;
    if ($('train-btn')) $('train-btn').disabled = !can || state.isTraining;
    if ($('dataset-hint')) $('dataset-hint').textContent = can
      ? ('已添加 真人' + state.added.real.length + ' / AI' + state.added.fake.length + ' 张，点击"增量训练"更新模型。')
      : '模型已内置，可直接检测。想让模型学习新图片？上传到上方即可增量训练。';
  }

  /* -------- 处理上传 -------- */
  function handleFiles(kind, fileList) {
    var files = Array.prototype.slice.call(fileList).filter(function (f) { return f.type && f.type.indexOf('image/') === 0; });
    if (!files.length) return;
    var target = state.added[kind];
    $('train-log').textContent = '正在提取 ' + files.length + ' 张图片特征...';
    Promise.all(files.map(function (f) {
      return window.FeatureExtractor.extractFromFile(f).catch(function (e) { term('[WARN] ' + e.message, 'warn'); return null; });
    })).then(function (results) {
      var added = 0;
      results.forEach(function (feat, i) {
        if (feat) { target.push({ x: feat, file: files[i], name: files[i].name }); added++; }
      });
      renderThumbs(); updateCounts();
      $('train-log').textContent = '新增 ' + added + ' 张' + (kind === 'real' ? '真人' : 'AI') + '图片特征。';
      term('[ OK ] 已载入 ' + added + ' 张' + (kind === 'real' ? '真人' : 'AI') + '图片', 'ok');
    });
  }

  /* -------- 增量训练 -------- */
  function incrementalTrain() {
    if (state.isTraining) return;
    if (!state.added.real.length && !state.added.fake.length) return;
    state.isTraining = true;
    $('train-btn').disabled = true;
    $('train-progress').hidden = false;
    $('progress-fill').style.width = '0%';
    $('train-log').textContent = '正在融合内置基线数据与新增样本，重新训练...\n';
    term('[ OK ] 开始增量训练（基线 + 新增）', 'ok');

    setTimeout(function () {
      /* 基线特征 + 新增特征 */
      var X = window.BASE_FEATURES.real.map(function (x) { return x.slice(); })
        .concat(window.BASE_FEATURES.fake.map(function (x) { return x.slice(); }));
      var y = window.BASE_FEATURES.real.map(function () { return 0; })
        .concat(window.BASE_FEATURES.fake.map(function () { return 1; }));
      state.added.real.forEach(function (s) { X.push(s.x.slice()); y.push(0); });
      state.added.fake.forEach(function (s) { X.push(s.x.slice()); y.push(1); });

      /* 分层划分验证集 */
      var trIdx = [], vaIdx = [];
      [0, 1].forEach(function (cls) {
        var idx = []; for (var i = 0; i < y.length; i++) if (y[i] === cls) idx.push(i);
        for (var k = idx.length - 1; k > 0; k--) { var j = Math.floor(Math.random() * (k + 1)); var t = idx[k]; idx[k] = idx[j]; idx[j] = t; }
        var nv = Math.max(3, Math.floor(idx.length * 0.15));
        vaIdx = vaIdx.concat(idx.slice(0, nv)); trIdx = trIdx.concat(idx.slice(nv));
      });
      var Xtr = trIdx.map(function (i) { return X[i]; }), ytr = trIdx.map(function (i) { return y[i]; });
      var Xva = vaIdx.map(function (i) { return X[i]; }), yva = vaIdx.map(function (i) { return y[i]; });

      var lr = parseFloat($('lr').value), epochs = parseInt($('epochs').value, 10);
      /* 训练过程进度：分块异步避免阻塞 */
      var model = trainModel(Xtr, ytr, { lr: lr, epochs: epochs, l2: 0.0001 });
      $('progress-fill').style.width = '100%';
      $('progress-text').textContent = '完成 · loss ' + model.lossHistory[model.lossHistory.length - 1].toFixed(4);

      /* 在独立验证集评估 */
      var tp = 0, tn = 0, fp = 0, fn2 = 0;
      Xva.forEach(function (x, i2) {
        var p = model.predictProb(x), pr = p >= model.threshold ? 1 : 0;
        if (yva[i2] === 1) { if (pr) tp++; else fn2++; } else { if (!pr) tn++; else fp++; }
      });
      var fmr = (fp + tn) ? fp / (fp + tn) : 0, fnmr = (fn2 + tp) ? fn2 / (fn2 + tp) : 0;
      var metrics = { accuracy: (tp + tn) / Xva.length, fmr: fmr, fnmr: fnmr, eer: (fmr + fnmr) / 2 };

      state.model = model; state.metrics = metrics; state.incremental = true;
      renderMetrics(metrics, '增量训练 · 训练 ' + Xtr.length + ' / 验证 ' + Xva.length + ' · 阈值 ' + model.threshold.toFixed(2));
      renderWeights(model); drawLoss(model.lossHistory);
      $('model-status-pct').textContent = pct(metrics.accuracy);
      $('train-log').textContent = '\n增量训练完成！验证准确率 ' + pct(metrics.accuracy) +
        '\nFMR ' + pct(metrics.fmr) + ' · FNMR ' + pct(metrics.fnmr) + ' · EER ' + pct(metrics.eer);
      term('[ OK ] 增量完成 · ACC ' + pct(metrics.accuracy), 'ok');
      $('train-progress').hidden = true; $('train-btn').disabled = false;
      state.isTraining = false;
    }, 50);
  }

  function resetToBaseline() {
    state.model = state.base; state.metrics = state.baselineMetrics; state.incremental = false;
    state.added = { real: [], fake: [] };
    renderThumbs(); updateCounts();
    renderMetrics(state.baselineMetrics, '内置基线模型 · 独立测试准确率 ' + pct(state.baselineMetrics.accuracy) + ' · 阈值 ' + state.base.threshold.toFixed(2));
    renderWeights(state.base);
    var cv = $('loss-canvas'); if (cv) { cv.getContext('2d').clearRect(0, 0, cv.width, cv.height); $('loss-empty').hidden = false; }
    $('train-log').textContent = '已恢复到内置基线模型。';
    term('[ OK ] 已恢复到内置模型', 'ok');
  }

  /* -------- 单图检测 -------- */
  function detectImage(file) {
    if (!state.model) { $('verdict').textContent = '模型加载中...'; return; }
    window.FeatureExtractor.extractFromFile(file).then(function (feat) {
      var p = state.model.predictProb ? state.model.predictProb(feat) : probWith(state.model, feat);
      var isFake = p >= state.model.threshold;
      $('detect-preview').src = URL.createObjectURL(file); $('detect-preview').hidden = false;
      $('ai-prob').textContent = pct(p); $('score-fill').style.width = (p * 100) + '%';
      var v = $('verdict'); v.textContent = isFake ? '⚠ AI 生成' : '✓ 真人图片';
      v.className = 'result-verdict ' + (isFake ? 'fake' : 'real');
      $('result-note').textContent = '判定阈值 ' + state.model.threshold.toFixed(2) +
        ' · ' + (state.incremental ? '增量训练模型' : '内置基线模型') +
        ' · FMR ' + pct(state.metrics.fmr) + ' / FNMR ' + pct(state.metrics.fnmr);
      term('[ OK ] 检测 P(AI)=' + pct(p) + ' → ' + (isFake ? 'AI' : '真人'), isFake ? 'pink' : 'ok');
    }).catch(function (e) { term('[WARN] ' + e.message, 'warn'); });
  }

  /* -------- 初始化 -------- */
  function init() {
    if ($('year')) $('year').textContent = new Date().getFullYear();
    var bootLines = [
      ['[ OK ] 初始化鉴伪引擎...', 'ok'],
      ['[ OK ] 加载统一特征提取器 (' + (window.FeatureExtractor.FEATURE_COUNT || 53) + '维)', 'ok'],
      ['[ OK ] 载入预训练模型（869张原图训练）...', 'ok'],
      ['[ OK ] 独立测试准确率 ' + (window.PRETRAINED_MODEL ? pct(window.PRETRAINED_MODEL.metrics.accuracy) : '--') + ' · 原图级隔离验证', 'ok'],
      ['[ OK ] 模型就绪，打开即可检测', 'ok']
    ];
    var i = 0;
    (function next() { if (i >= bootLines.length) return; term(bootLines[i][0], bootLines[i][1]); i++; setTimeout(next, 180); })();

    if (window.PRETRAINED_MODEL) {
      var base = window.PRETRAINED_MODEL;
      /* 给基线模型加上 predictProb 方法 */
      base.predictProb = function (x) { return probWith(base, x); };
      state.base = base; state.baselineMetrics = base.metrics;
      state.model = base; state.metrics = base.metrics;
      renderMetrics(base.metrics, '内置基线模型 · 独立测试准确率 ' + pct(base.metrics.accuracy) + ' · 阈值 ' + base.threshold.toFixed(2));
      renderWeights(base);
      $('model-status-pct').textContent = pct(base.metrics.accuracy);
      if ($('engine-badge')) $('engine-badge').textContent = 'ENGINE // MODEL LOADED';
      if ($('status-chip')) $('status-chip').textContent = '● MODEL READY';
    }

    /* 事件绑定 */
    ['real', 'fake'].forEach(function (kind) {
      var input = $(kind + '-input'); if (!input) return;
      input.addEventListener('change', function () { handleFiles(kind, input.files); input.value = ''; });
      var box = input.parentNode;
      ['dragenter', 'dragover'].forEach(function (ev) { box.addEventListener(ev, function (e) { e.preventDefault(); box.classList.add('dragover'); }); });
      ['dragleave', 'drop'].forEach(function (ev) { box.addEventListener(ev, function (e) { e.preventDefault(); box.classList.remove('dragover'); }); });
      box.addEventListener('drop', function (e) { handleFiles(kind, e.dataTransfer.files); });
    });
    if ($('train-btn')) $('train-btn').addEventListener('click', incrementalTrain);
    if ($('reset-btn')) $('reset-btn').addEventListener('click', resetToBaseline);
    updateCounts();

    var sliders = [['lr', 'lr-val', function (v) { return parseFloat(v).toFixed(2); }], ['epochs', 'epochs-val', function (v) { return v; }]];
    sliders.forEach(function (s) { var el = $(s[0]); if (el) el.addEventListener('input', function () { $(s[1]).textContent = s[2](el.value); }); });

    var di = $('detect-input');
    if (di) di.addEventListener('change', function () { if (di.files[0]) detectImage(di.files[0]); });
    var drop = di ? di.parentNode : null;
    if (drop) {
      ['dragenter', 'dragover'].forEach(function (ev) { drop.addEventListener(ev, function (e) { e.preventDefault(); drop.style.borderColor = '#00f0ff'; }); });
      ['dragleave', 'drop'].forEach(function (ev) { drop.addEventListener(ev, function (e) { e.preventDefault(); drop.style.borderColor = ''; }); });
      drop.addEventListener('drop', function (e) { if (e.dataTransfer.files[0]) detectImage(e.dataTransfer.files[0]); });
    }

    if ('IntersectionObserver' in window) {
      var io = new IntersectionObserver(function (entries) { entries.forEach(function (en) { if (en.isIntersecting) { en.target.classList.add('in'); io.unobserve(en.target); } }); }, { threshold: 0.08 });
      document.querySelectorAll('.reveal').forEach(function (n) { io.observe(n); });
    } else { document.querySelectorAll('.reveal').forEach(function (n) { n.classList.add('in'); }); }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
