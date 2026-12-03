/* ============================================================
 * app.js — AI 鉴伪实验室主控逻辑
 * ============================================================ */
(function () {
  'use strict';

  var state = {
    realFeatures: [],
    fakeFeatures: [],
    realFiles: [],
    fakeFiles: [],
    model: null,
    metrics: null
  };

  function byId(id) { return document.getElementById(id); }
  function pct(v) { return (v * 100).toFixed(1) + '%'; }

  /* ---------- Terminal ---------- */
  function termLine(text, cls) {
    var out = byId('terminal-output');
    var span = document.createElement('span');
    if (cls) span.className = cls;
    span.textContent = text + '\n';
    out.appendChild(span);
    out.scrollTop = out.scrollHeight;
  }
  function bootTerminal() {
    var lines = [
      ['[ OK ] 初始化鉴伪引擎...', 'ok'],
      ['[ OK ] 加载图像特征提取器 (24维)', 'ok'],
      ['[ OK ] 加载逻辑回归训练模块', 'ok'],
      ['[WARN] 等待训练数据输入', 'warn'],
      ['[ OK ] 系统就绪，本地计算模式', 'ok']
    ];
    var i = 0;
    function next() {
      if (i >= lines.length) return;
      termLine(lines[i][0], lines[i][1]);
      i++;
      setTimeout(next, 220);
    }
    setTimeout(next, 300);
  }

  /* ---------- Data handling ---------- */
  function updateCounts() {
    byId('real-count').textContent = state.realFiles.length + ' 张';
    byId('fake-count').textContent = state.fakeFiles.length + ' 张';
    var total = state.realFeatures.length + state.fakeFeatures.length;
    var canTrain = state.realFeatures.length >= 1 && state.fakeFeatures.length >= 1;
    byId('train-btn').disabled = !canTrain;
    byId('dataset-hint').textContent = canTrain
      ? ('数据就绪：真人 ' + state.realFeatures.length + ' / AI ' + state.fakeFeatures.length + '，可以开始训练。')
      : ('至少需要两类各 1 张图片才能训练。当前真人 ' + state.realFeatures.length + ' / AI ' + state.fakeFeatures.length + '。');
    if (state.model && state.model.trained) byId('model-status-pct').parentNode && (byId('model-status-pct').textContent = '100%');
  }

  function renderThumbs() {
    var strip = byId('thumb-strip');
    strip.innerHTML = '';
    state.realFiles.concat(state.fakeFiles).forEach(function (item, idx) {
      var isFake = idx >= state.realFiles.length;
      var url = URL.createObjectURL(item.file);
      var img = document.createElement('img');
      img.src = url;
      img.className = 'thumb' + (isFake ? ' fake' : '');
      img.title = (isFake ? 'AI: ' : '真人: ') + item.file.name;
      img.onload = function () { URL.revokeObjectURL(url); };
      strip.appendChild(img);
    });
  }

  function handleFiles(kind, fileList) {
    var files = Array.prototype.slice.call(fileList).filter(function (f) {
      return f.type && f.type.indexOf('image/') === 0;
    });
    if (!files.length) return;

    var target = kind === 'real' ? state.realFiles : state.fakeFiles;
    var featTarget = kind === 'real' ? state.realFeatures : state.fakeFeatures;
    var log = byId('train-log');
    log.textContent = '正在提取 ' + files.length + ' 张图片的特征...';

    Promise.all(files.map(function (f) {
      return window.FeatureExtractor.extractFromFile(f).catch(function (e) {
        termLine('[WARN] ' + e.message, 'warn');
        return null;
      });
    })).then(function (results) {
      results.forEach(function (feat, i) {
        if (feat) {
          featTarget.push(feat);
          target.push({ file: files[i], name: files[i].name });
        }
      });
      renderThumbs();
      updateCounts();
      log.textContent = '特征提取完成：新增 ' + results.filter(Boolean).length + ' 张。总样本 ' +
        (state.realFeatures.length + state.fakeFeatures.length) + ' 张。';
      termLine('[ OK ] 已载入 ' + results.filter(Boolean).length + ' 张' + (kind === 'real' ? '真人' : 'AI') + '图片', 'ok');
    });
  }

  /* ---------- Demo data ---------- */
  function loadDemo() {
    state.realFiles = []; state.fakeFiles = [];
    state.realFeatures = []; state.fakeFeatures = [];
    for (var i = 0; i < 30; i++) {
      state.realFeatures.push(window.FeatureExtractor.generateDemoSample(false, i * 7 + 11));
      state.realFiles.push({ file: { name: 'real_' + (i + 1) + '.png' }, name: 'real_' + (i + 1) + '.png' });
      state.fakeFeatures.push(window.FeatureExtractor.generateDemoSample(true, i * 13 + 3));
      state.fakeFiles.push({ file: { name: 'ai_' + (i + 1) + '.png' }, name: 'ai_' + (i + 1) + '.png' });
    }
    renderThumbs();
    updateCounts();
    byId('train-log').textContent = '已载入 60 张内置示例样本（真人30 / AI30）。点击"开始训练"体验完整流程。';
    termLine('[ OK ] 内置示例数据已载入 (60 samples)', 'ok');
  }

  function clearData() {
    state.realFiles = []; state.fakeFiles = [];
    state.realFeatures = []; state.fakeFeatures = [];
    state.model = null; state.metrics = null;
    renderThumbs();
    updateCounts();
    resetMetrics();
    byId('train-log').textContent = '数据已清空。';
    byId('weights-chart').innerHTML = '<div class="empty-state">训练后显示特征权重</div>';
    byId('loss-empty').hidden = false;
    var cv = byId('loss-canvas');
    var ctx = cv.getContext('2d'); ctx.clearRect(0, 0, cv.width, cv.height);
    byId('model-status-pct').textContent = '0%';
    byId('verdict').textContent = '等待图片...';
    byId('verdict').className = 'result-verdict';
    byId('ai-prob').textContent = '--';
    byId('score-fill').style.width = '0%';
  }

  /* ---------- Training ---------- */
  function train() {
    var X = state.realFeatures.map(function (f) { return f.slice(); })
      .concat(state.fakeFeatures.map(function (f) { return f.slice(); }));
    var y = state.realFeatures.map(function () { return 0; })
      .concat(state.fakeFeatures.map(function () { return 1; }));

    // 分层划分训练/验证
    var valRatio = parseInt(byId('val-ratio').value, 10) / 100;
    var trainIdx = [], valIdx = [];
    [0, 1].forEach(function (cls) {
      var idxs = [];
      for (var i = 0; i < y.length; i++) if (y[i] === cls) idxs.push(i);
      // 简单打乱
      for (var k = idxs.length - 1; k > 0; k--) {
        var j = Math.floor(Math.random() * (k + 1));
        var t = idxs[k]; idxs[k] = idxs[j]; idxs[j] = t;
      }
      var nVal = Math.max(1, Math.floor(idxs.length * valRatio));
      valIdx = valIdx.concat(idxs.slice(0, nVal));
      trainIdx = trainIdx.concat(idxs.slice(nVal));
    });

    var Xtr = trainIdx.map(function (i) { return X[i]; });
    var ytr = trainIdx.map(function (i) { return y[i]; });
    var Xval = valIdx.map(function (i) { return X[i]; });
    var yval = valIdx.map(function (i) { return y[i]; });

    var lr = parseFloat(byId('lr').value);
    var epochs = parseInt(byId('epochs').value, 10);

    byId('train-btn').disabled = true;
    byId('train-progress').hidden = false;
    byId('progress-fill').style.width = '0%';
    byId('train-log').textContent = '正在训练模型...\n';
    termLine('[ OK ] 开始训练: ' + Xtr.length + ' 训练 / ' + Xval.length + ' 验证', 'ok');

    var model = new window.LogisticModel(24);
    model.train(Xtr, ytr, { lr: lr, epochs: epochs, l2: 0.001 }, function (progress, loss, ep) {
      byId('progress-fill').style.width = (progress * 100).toFixed(0) + '%';
      byId('progress-text').textContent = 'Epoch ' + ep + '/' + epochs + ' · loss ' + loss.toFixed(4);
      if (ep % Math.max(1, Math.floor(epochs / 6)) === 0) {
        byId('train-log').textContent += 'epoch ' + ep + ' | loss ' + loss.toFixed(4) + '\n';
        byId('train-log').scrollTop = byId('train-log').scrollHeight;
      }
    });

    setTimeout(function () {
      state.model = model;
      state.metrics = model.evaluate(Xval, yval);
      var m = state.metrics;
      byId('fmr').textContent = pct(m.fmr);
      byId('fnmr').textContent = pct(m.fnmr);
      byId('acc').textContent = pct(m.accuracy);
      byId('eer').textContent = pct(m.eer);
      byId('fmr-bar').style.width = (m.fmr * 100) + '%';
      byId('fnmr-bar').style.width = (m.fnmr * 100) + '%';
      byId('acc-bar').style.width = (m.accuracy * 100) + '%';
      byId('eer-bar').style.width = (m.eer * 100) + '%';
      byId('dataset-stat').textContent = '训练集 ' + Xtr.length + ' / 验证集 ' + Xval.length + ' · 判定阈值 ' + m.threshold.toFixed(2);
      byId('train-progress').hidden = true;
      byId('train-btn').disabled = false;
      byId('train-log').textContent += '\n训练完成！验证集准确率 ' + pct(m.accuracy) + '\n阈值 ' + m.threshold.toFixed(2) + ' | FMR ' + pct(m.fmr) + ' | FNMR ' + pct(m.fnmr);
      byId('model-status-pct').textContent = '100%';
      termLine('[ OK ] 训练完成 · ACC ' + pct(m.accuracy) + ' · EER ' + pct(m.eer), 'ok');
      renderWeights(model);
      drawLoss(model.lossHistory);
    }, 60);
  }

  function resetMetrics() {
    ['fmr', 'fnmr', 'acc', 'eer'].forEach(function (id) { byId(id).textContent = '--'; });
    ['fmr-bar', 'fnmr-bar', 'acc-bar', 'eer-bar'].forEach(function (id) { byId(id).style.width = '0%'; });
    byId('dataset-stat').textContent = '训练集 0 / 验证集 0';
  }

  /* ---------- Visualization ---------- */
  function renderWeights(model) {
    var weights = model.getWeights();
    var names = window.FeatureExtractor.FEATURE_NAMES;
    var maxAbs = 0.001;
    weights.forEach(function (w) { maxAbs = Math.max(maxAbs, Math.abs(w)); });
    var pairs = weights.map(function (w, i) { return { w: w, name: names[i] }; });
    pairs.sort(function (a, b) { return Math.abs(b.w) - Math.abs(a.w); });

    var html = '';
    pairs.forEach(function (p) {
      var width = (Math.abs(p.w) / maxAbs * 50).toFixed(1);
      var cls = p.w >= 0 ? 'pos' : 'neg';
      html += '<div class="weight-row">' +
        '<span class="w-label" title="' + p.name + '">' + p.name + '</span>' +
        '<span class="weight-track"><i class="weight-fill ' + cls + '" style="width:' + width + '%"></i></span>' +
        '<span class="weight-val">' + (p.w >= 0 ? '+' : '') + p.w.toFixed(2) + '</span>' +
        '</div>';
    });
    byId('weights-chart').innerHTML = html;
  }

  function drawLoss(history) {
    var cv = byId('loss-canvas');
    var ctx = cv.getContext('2d');
    var W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    byId('loss-empty').hidden = true;
    if (!history || !history.length) return;

    ctx.strokeStyle = 'rgba(0,240,255,0.15)';
    ctx.lineWidth = 1;
    for (var g = 0; g <= 4; g++) {
      var gy = 20 + (H - 40) * g / 4;
      ctx.beginPath(); ctx.moveTo(40, gy); ctx.lineTo(W - 10, gy); ctx.stroke();
    }
    var maxL = Math.max.apply(null, history);
    var minL = Math.min.apply(null, history);
    var range = maxL - minL || 1;
    ctx.strokeStyle = '#00f0ff';
    ctx.lineWidth = 2;
    ctx.shadowColor = '#00f0ff';
    ctx.shadowBlur = 8;
    ctx.beginPath();
    history.forEach(function (l, i) {
      var x = 40 + (W - 50) * i / (history.length - 1);
      var y = 20 + (H - 40) * (1 - (l - minL) / range);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.fillStyle = '#7d8ba3';
    ctx.font = '11px monospace';
    ctx.fillText(maxL.toFixed(3), 4, 26);
    ctx.fillText(minL.toFixed(3), 4, H - 16);
    ctx.fillText('0', 38, H - 4);
    ctx.fillText(history.length, W - 24, H - 4);
  }

  /* ---------- Detection ---------- */
  function detectImage(file) {
    if (!state.model || !state.model.trained) {
      byId('verdict').textContent = '请先训练模型';
      byId('result-note').textContent = '需要先用实验室的数据训练模型，才能进行检测。';
      return;
    }
    window.FeatureExtractor.extractFromFile(file).then(function (feat) {
      var p = state.model.predictProb(feat);
      var isFake = p >= state.model.threshold;
      byId('detect-preview').src = URL.createObjectURL(file);
      byId('detect-preview').hidden = false;
      byId('ai-prob').textContent = pct(p);
      byId('score-fill').style.width = (p * 100) + '%';
      var verdict = byId('verdict');
      verdict.textContent = isFake ? '⚠ AI 生成' : '✓ 真人图片';
      verdict.className = 'result-verdict ' + (isFake ? 'fake' : 'real');
      byId('result-note').textContent = '判定阈值 ' + state.model.threshold.toFixed(2) +
        ' · ' + (isFake ? '概率超过阈值，判为 AI 生成' : '概率低于阈值，判为真人') +
        ' · FMR ' + pct(state.metrics.fmr) + ' / FNMR ' + pct(state.metrics.fnmr);
      termLine('[ OK ] 检测完成: P(AI)=' + pct(p) + ' → ' + (isFake ? 'AI' : '真人'), isFake ? 'pink' : 'ok');
    });
  }

  /* ---------- Events ---------- */
  function init() {
    bootTerminal();
    byId('year').textContent = new Date().getFullYear();

    ['real', 'fake'].forEach(function (kind) {
      var input = byId(kind + '-input');
      input.addEventListener('change', function () {
        handleFiles(kind, input.files);
        input.value = '';
      });
      var box = input.parentNode;
      ['dragenter', 'dragover'].forEach(function (ev) {
        box.addEventListener(ev, function (e) { e.preventDefault(); box.classList.add('dragover'); });
      });
      ['dragleave', 'drop'].forEach(function (ev) {
        box.addEventListener(ev, function (e) { e.preventDefault(); box.classList.remove('dragover'); });
      });
      box.addEventListener('drop', function (e) { handleFiles(kind, e.dataTransfer.files); });
    });

    byId('load-demo').addEventListener('click', loadDemo);
    byId('clear-data').addEventListener('click', clearData);
    byId('train-btn').addEventListener('click', train);

    var sliders = [
      ['lr', 'lr-val', function (v) { return parseFloat(v).toFixed(2); }],
      ['epochs', 'epochs-val', function (v) { return v; }],
      ['val-ratio', 'val-ratio-val', function (v) { return v + '%'; }]
    ];
    sliders.forEach(function (s) {
      var el = byId(s[0]);
      el.addEventListener('input', function () { byId(s[1]).textContent = s[2](el.value); });
    });

    var detectInput = byId('detect-input');
    detectInput.addEventListener('change', function () {
      if (detectInput.files[0]) detectImage(detectInput.files[0]);
    });
    var drop = detectInput.parentNode;
    ['dragenter', 'dragover'].forEach(function (ev) {
      drop.addEventListener(ev, function (e) { e.preventDefault(); drop.style.borderColor = '#00f0ff'; });
    });
    ['dragleave', 'drop'].forEach(function (ev) {
      drop.addEventListener(ev, function (e) { e.preventDefault(); drop.style.borderColor = ''; });
    });
    drop.addEventListener('drop', function (e) {
      if (e.dataTransfer.files[0]) detectImage(e.dataTransfer.files[0]);
    });

    // reveal animation
    if ('IntersectionObserver' in window) {
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (en) {
          if (en.isIntersecting) { en.target.classList.add('in'); io.unobserve(en.target); }
        });
      }, { threshold: 0.08 });
      document.querySelectorAll('.reveal').forEach(function (n) { io.observe(n); });
    } else {
      document.querySelectorAll('.reveal').forEach(function (n) { n.classList.add('in'); });
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
