/* ============================================================
 * model.js — 浏览器端逻辑回归鉴伪模型
 * 纯 JS 实现：标准化 → 梯度下降 →  sigmoid 分类
 * 指标：FMR / FNMR / Accuracy / EER
 * ============================================================ */
(function (global) {
  'use strict';

  function LogisticModel(featureCount) {
    this.n = featureCount || 24;
    this.w = new Float64Array(this.n);
    this.b = 0;
    this.mean = new Float64Array(this.n);
    this.std = new Float64Array(this.n);
    this.trained = false;
    this.lossHistory = [];
    this.threshold = 0.5;
  }

  LogisticModel.prototype.sigmoid = function (z) {
    if (z >= 0) { var e = Math.exp(-z); return 1 / (1 + e); }
    var e2 = Math.exp(z); return e2 / (1 + e2);
  };

  LogisticModel.prototype.fitScaler = function (X) {
    var n = this.n, m = X.length, j, i;
    for (j = 0; j < n; j++) {
      var s = 0;
      for (i = 0; i < m; i++) s += X[i][j];
      this.mean[j] = s / m;
      var v = 0;
      for (i = 0; i < m; i++) { var d = X[i][j] - this.mean[j]; v += d * d; }
      this.std[j] = Math.sqrt(v / m) || 1;
    }
  };

  LogisticModel.prototype.normalize = function (x) {
    var out = new Float64Array(this.n);
    for (var j = 0; j < this.n; j++) out[j] = (x[j] - this.mean[j]) / this.std[j];
    return out;
  };

  LogisticModel.prototype.train = function (X, y, opts, onProgress) {
    opts = opts || {};
    var lr = opts.lr || 0.1;
    var epochs = opts.epochs || 500;
    var l2 = opts.l2 === undefined ? 0.001 : opts.l2;
    var m = X.length;
    if (!m) throw new Error('没有训练数据');

    this.fitScaler(X);
    var Xn = new Array(m);
    for (var i = 0; i < m; i++) Xn[i] = this.normalize(X[i]);

    var n = this.n;
    var w = new Float64Array(n);
    var b = 0;
    this.lossHistory = [];

    for (var ep = 0; ep < epochs; ep++) {
      var gw = new Float64Array(n), gb = 0, loss = 0;
      for (i = 0; i < m; i++) {
        var z = b;
        for (var j = 0; j < n; j++) z += w[j] * Xn[i][j];
        var p = this.sigmoid(z);
        var err = p - y[i];
        loss += -(y[i] * Math.log(p + 1e-12) + (1 - y[i]) * Math.log(1 - p + 1e-12));
        gb += err;
        for (j = 0; j < n; j++) gw[j] += err * Xn[i][j];
      }
      loss /= m;
      gb /= m;
      for (j = 0; j < n; j++) {
        gw[j] /= m;
        gw[j] += l2 * w[j];
      }
      loss += 0.5 * l2 * this.dot(w, w);

      for (j = 0; j < n; j++) w[j] -= lr * gw[j];
      b -= lr * gb;

      this.lossHistory.push(loss);
      if (onProgress && (ep % Math.max(1, Math.floor(epochs / 20)) === 0 || ep === epochs - 1)) {
        onProgress((ep + 1) / epochs, loss, ep + 1);
      }
    }

    this.w = w;
    this.b = b;
    this.trained = true;
    this.findThreshold(Xn, y);
    return this;
  };

  LogisticModel.prototype.dot = function (a, b) {
    var s = 0;
    for (var i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  };

  LogisticModel.prototype.predictProb = function (x) {
    if (!this.trained) return 0.5;
    var xn = this.normalize(x);
    return this.sigmoid(this.b + this.dot(this.w, xn));
  };

  LogisticModel.prototype.predict = function (x, threshold) {
    return this.predictProb(x) >= (threshold === undefined ? this.threshold : threshold) ? 1 : 0;
  };

  // 在训练数据上搜索使 FMR 与 FNMR 最接近的阈值（EER 点）
  LogisticModel.prototype.findThreshold = function (Xn, y) {
    var best = 0.5, bestDiff = Infinity;
    for (var t = 0.05; t <= 0.951; t += 0.01) {
      var fm = 0, fn = 0, nc = 0, nf = 0;
      for (var i = 0; i < Xn.length; i++) {
        var p = this.sigmoid(this.b + this.dot(this.w, Xn[i]));
        var pred = p >= t ? 1 : 0;
        if (y[i] === 1) { nf++; if (pred === 0) fn++; } // 1=AI生成; 漏检=FNMR
        else { nc++; if (pred === 1) fm++; }            // 0=真人; 误判=FMR
      }
      var fmr = nc ? fm / nc : 0;
      var fnmr = nf ? fn / nf : 0;
      var diff = Math.abs(fmr - fnmr);
      if (diff < bestDiff) { bestDiff = diff; best = t; }
    }
    this.threshold = best;
  };

  // 计算指标。y: 1=AI生成图, 0=真人图
  // FMR = AI图被判真人 / 全部真人? 按标准: FMR=误接受(负样本判正)
  // 这里定义正类=AI生成(1)。FMR=真人被判AI(误报); FNMR=AI被判真人(漏报)
  LogisticModel.prototype.evaluate = function (X, y, threshold) {
    var t = threshold === undefined ? this.threshold : threshold;
    var tp = 0, tn = 0, fp = 0, fn = 0;
    for (var i = 0; i < X.length; i++) {
      var pred = this.predict(X[i], t);
      if (y[i] === 1) { if (pred === 1) tp++; else fn++; }
      else { if (pred === 0) tn++; else fp++; }
    }
    // FMR(False Match Rate): 真人(fp)被当成AI → fp/(fp+tn)
    // FNMR(False Non-Match): AI(fn)被当成真人 → fn/(fn+tp)
    var fmr = (fp + tn) ? fp / (fp + tn) : 0;
    var fnmr = (fn + tp) ? fn / (fn + tp) : 0;
    var acc = X.length ? (tp + tn) / X.length : 0;
    return {
      fmr: fmr, fnmr: fnmr, accuracy: acc,
      eer: (fmr + fnmr) / 2,
      tp: tp, tn: tn, fp: fp, fn: fn,
      threshold: t, total: X.length
    };
  };

  LogisticModel.prototype.getWeights = function () {
    var out = [];
    for (var j = 0; j < this.n; j++) out.push(this.w[j] / (this.std[j] || 1));
    return out;
  };

  global.LogisticModel = LogisticModel;
})(window);
