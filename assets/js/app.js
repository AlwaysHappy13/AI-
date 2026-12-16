/* ============================================================
 * app.js — AI 鉴伪实验室主控（CNN 版）
 * 检测管线：图片 → CNN 主干（冻结）→ 128维嵌入 → FC 分类头 → AI 概率
 * 增量训练：冻结主干，只在浏览器端重训 FC 头（129 个参数，毫秒级）。
 * ============================================================ */
(function () {
  'use strict';

  var state = {
    cnn: null,           // CNN_MODEL（主干权重 + 基线 FC 头 + 基线嵌入）
    baseHead: null,      // 内置 FC 头
    head: null,          // 当前生效 FC 头（初始=baseHead，增量后=新头）
    baselineMetrics: null,
    metrics: null,
    incremental: false,
    added: { real: [], fake: [] },   // {emb, file, name}
    baseEmb: null,       // Float32Array(N*dim)
    baseY: null,
    isTraining: false
  };

  function $(id) { return document.getElementById(id); }
  function pct(v) { return (v * 100).toFixed(1) + '%'; }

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

  /* -------- FC 头权重可视化（128 维 CNN 嵌入） -------- */
  function renderWeights(head) {
    var maxAbs = 0.001, i;
    var weights = [];
    for (i = 0; i < head.W.length; i++) weights.push(head.W[i] / (head.sd[i] || 1));
    weights.forEach(function (w) { maxAbs = Math.max(maxAbs, Math.abs(w)); });
    var pairs = weights.map(function (w, i2) { return { w: w, name: 'CNN 嵌入维度 #' + i2 }; });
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
      : 'CNN 模型已内置，可直接检测。想让模型学习新图片？上传到上方即可增量训练。';
  }

  /* -------- 处理上传：图片 → CNN 嵌入 -------- */
  function handleFiles(kind, fileList) {
    var files = Array.prototype.slice.call(fileList).filter(function (f) { return f.type && f.type.indexOf('image/') === 0; });
    if (!files.length) return;
    var target = state.added[kind];
    $('train-log').textContent = '正在用 CNN 提取 ' + files.length + ' 张图片的嵌入特征...';
    var done = 0;
    Promise.all(files.map(function (f) {
      return window.CNNInfer.loadImagePixels(f, state.cnn.size)
        .then(function (px) { return window.CNNInfer.embedding(px, state.cnn); })
        .then(function (emb) {
          done++;
          $('train-log').textContent = 'CNN 特征提取中 ' + done + '/' + files.length + '...';
          return { emb: emb, file: f, name: f.name };
        })
        .catch(function (e) { term('[WARN] ' + (e && e.message || e), 'warn'); return null; });
    })).then(function (results) {
      var added = 0;
      results.forEach(function (r) { if (r) { target.push(r); added++; } });
      renderThumbs(); updateCounts();
      $('train-log').textContent = '新增 ' + added + ' 张' + (kind === 'real' ? '真人' : 'AI') + '图片的 CNN 嵌入。';
      term('[ OK ] 已载入 ' + added + ' 张' + (kind === 'real' ? '真人' : 'AI') + '图片（CNN 嵌入）', 'ok');
    });
  }

  /* -------- 增量训练（只重训 FC 头） -------- */
  function incrementalTrain() {
    if (state.isTraining) return;
    if (!state.added.real.length && !state.added.fake.length) return;
    state.isTraining = true;
    $('train-btn').disabled = true;
    $('train-progress').hidden = false;
    $('progress-fill').style.width = '30%';
    $('progress-text').textContent = '融合基线嵌入与新样本...';
    $('train-log').textContent = '正在融合内置基线嵌入与新增样本，重训 CNN 分类头...\n';
    term('[ OK ] 开始增量训练（冻结主干，重训 FC 头）', 'ok');

    setTimeout(function () {
      var dim = state.cnn.embDim;
      var nBase = state.baseY.length;
      var nNewR = state.added.real.length, nNewF = state.added.fake.length;
      var n = nBase + nNewR + nNewF;
      var E = new Float32Array(n * dim);
      E.set(state.baseEmb, 0);
      var y = state.baseY.slice();
      state.added.real.forEach(function (s, i) { E.set(s.emb, (nBase + i) * dim); y.push(0); });
      state.added.fake.forEach(function (s, i) { E.set(s.emb, (nBase + nNewR + i) * dim); y.push(1); });

      /* 分层留出 15% 做验证 */
      var trIdx = [], vaIdx = [];
      [0, 1].forEach(function (cls) {
        var idx = []; for (var i = 0; i < n; i++) if (y[i] === cls) idx.push(i);
        for (var k = idx.length - 1; k > 0; k--) { var j = Math.floor(Math.random() * (k + 1)); var t = idx[k]; idx[k] = idx[j]; idx[j] = t; }
        var nv = Math.max(3, Math.floor(idx.length * 0.15));
        vaIdx = vaIdx.concat(idx.slice(0, nv)); trIdx = trIdx.concat(idx.slice(nv));
      });
      var Etr = new Float32Array(trIdx.length * dim), ytr = [];
      trIdx.forEach(function (ii, k) { Etr.set(E.subarray(ii * dim, ii * dim + dim), k * dim); ytr.push(y[ii]); });

      var lr = parseFloat($('lr').value), epochs = parseInt($('epochs').value, 10);
      var head = window.CNNHead.trainHead(Etr, ytr, trIdx.length, dim, { lr: lr, epochs: epochs, l2: 0.001 });
      $('progress-fill').style.width = '80%';

      /* 验证集评估 */
      var tp = 0, tn = 0, fp = 0, fn = 0;
      vaIdx.forEach(function (ii) {
        var emb = E.subarray(ii * dim, ii * dim + dim);
        var p = window.CNNHead.predictWithHead(emb, head);
        var pr = p >= head.threshold ? 1 : 0;
        if (y[ii] === 1) { if (pr) tp++; else fn++; } else { if (!pr) tn++; else fp++; }
      });
      var fmr = (fp + tn) ? fp / (fp + tn) : 0, fnmr = (fn + tp) ? fn / (fn + tp) : 0;
      var metrics = { accuracy: (tp + tn) / vaIdx.length, fmr: fmr, fnmr: fnmr, eer: (fmr + fnmr) / 2 };

      state.head = head; state.metrics = metrics; state.incremental = true;
      renderMetrics(metrics, '增量训练 · CNN嵌入 训练 ' + trIdx.length + ' / 验证 ' + vaIdx.length + ' · 阈值 ' + head.threshold.toFixed(2));
      renderWeights(head); drawLoss(head.lossHistory);
      $('progress-fill').style.width = '100%';
      $('progress-text').textContent = '完成 · loss ' + head.lossHistory[head.lossHistory.length - 1].toFixed(4);
      $('model-status-pct').textContent = pct(metrics.accuracy);
      $('train-log').textContent = '\n增量训练完成！验证准确率 ' + pct(metrics.accuracy) +
        '\nFMR ' + pct(metrics.fmr) + ' · FNMR ' + pct(metrics.fnmr) + ' · EER ' + pct(metrics.eer);
      term('[ OK ] 增量完成 · ACC ' + pct(metrics.accuracy), 'ok');
      $('train-progress').hidden = true; $('train-btn').disabled = false;
      state.isTraining = false;
    }, 50);
  }

  function resetToBaseline() {
    state.head = state.baseHead; state.metrics = state.baselineMetrics; state.incremental = false;
    state.added = { real: [], fake: [] };
    renderThumbs(); updateCounts();
    renderMetrics(state.baselineMetrics, '内置 CNN 模型 · 独立测试准确率 ' + pct(state.baselineMetrics.accuracy) + ' · 阈值 ' + state.baseHead.threshold.toFixed(2));
    renderWeights(state.baseHead);
    var cv = $('loss-canvas'); if (cv) { cv.getContext('2d').clearRect(0, 0, cv.width, cv.height); $('loss-empty').hidden = false; }
    $('train-log').textContent = '已恢复到内置 CNN 模型。';
    term('[ OK ] 已恢复到内置模型', 'ok');
  }

  /* -------- 单图检测 -------- */
  function detectImage(file) {
    if (!state.head) { $('verdict').textContent = '模型加载中...'; return; }
    $('verdict').textContent = 'CNN 推理中...';
    window.CNNInfer.loadImagePixels(file, state.cnn.size).then(function (px) {
      var emb = window.CNNInfer.embedding(px, state.cnn);
      var p = window.CNNHead.predictWithHead(emb, state.head);
      var isFake = p >= state.head.threshold;
      $('detect-preview').src = URL.createObjectURL(file); $('detect-preview').hidden = false;
      $('ai-prob').textContent = pct(p); $('score-fill').style.width = (p * 100) + '%';
      var v = $('verdict'); v.textContent = isFake ? '⚠ AI 生成' : '✓ 真人图片';
      v.className = 'result-verdict ' + (isFake ? 'fake' : 'real');
      $('result-note').textContent = '判定阈值 ' + state.head.threshold.toFixed(2) +
        ' · ' + (state.incremental ? '增量训练模型' : '内置 CNN 模型') +
        ' · FMR ' + pct(state.metrics.fmr) + ' / FNMR ' + pct(state.metrics.fnmr);
      term('[ OK ] 检测 P(AI)=' + pct(p) + ' → ' + (isFake ? 'AI' : '真人'), isFake ? 'pink' : 'ok');
    }).catch(function (e) { term('[WARN] ' + (e && e.message || e), 'warn'); });
  }

  /* -------- 初始化 -------- */
  function init() {
    if ($('year')) $('year').textContent = new Date().getFullYear();

    if (window.CNN_MODEL) {
      var cnn = window.CNN_MODEL;
      state.cnn = cnn;
      /* 内置 FC 头：恒等标准化（PyTorch 导出权重直接作用于原始嵌入） */
      state.baseHead = {
        W: cnn.fcW, b: cnn.fcB, threshold: cnn.threshold,
        mu: cnn.fcW.map(function () { return 0; }),
        sd: cnn.fcW.map(function () { return 1; })
      };
      state.head = state.baseHead;
      state.baseEmb = window.CNNHead.decodeEmb(cnn.baseEmb, cnn.baseY.length, cnn.embDim);
      state.baseY = cnn.baseY.slice();
      state.baselineMetrics = cnn.metrics; state.metrics = cnn.metrics;

      var bootLines = [
        ['[ OK ] 初始化 CNN 鉴伪引擎...', 'ok'],
        ['[ OK ] 加载卷积神经网络（4×Conv + GAP + FC，' + (cnn.params / 1000).toFixed(0) + 'K 参数）', 'ok'],
        ['[ OK ] 训练数据 ' + cnn.trainCount + ' 张（LFW 真人 + StyleGAN 人脸，共 1.3 万级）', 'ok'],
        ['[ OK ] 独立测试准确率 ' + pct(cnn.metrics.accuracy) + ' · 身份级隔离验证', 'ok'],
        ['[ OK ] 模型就绪，打开即可检测', 'ok']
      ];
      var i = 0;
      (function next() { if (i >= bootLines.length) return; term(bootLines[i][0], bootLines[i][1]); i++; setTimeout(next, 180); })();

      renderMetrics(cnn.metrics, '内置 CNN 模型 · 独立测试准确率 ' + pct(cnn.metrics.accuracy) + ' · 阈值 ' + cnn.threshold.toFixed(2));
      renderWeights(state.baseHead);
      $('model-status-pct').textContent = pct(cnn.metrics.accuracy);
      if ($('engine-badge')) $('engine-badge').textContent = 'ENGINE // CNN LOADED';
      if ($('status-chip')) $('status-chip').textContent = '● CNN READY';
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
