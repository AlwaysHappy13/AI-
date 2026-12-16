/**
 * cnn_head.js — CNN FC 头的浏览器端增量训练
 * 主干 CNN 冻结提特征（128 维嵌入），只训练最后的 FC 分类头（129 个参数）。
 * 训练速度快（毫秒级），适合浏览器实时增量学习。
 */
(function (global) {
  'use strict';

  /** 解码 base64 Float32Array */
  function decodeEmb(b64, n, dim) {
    var bin = atob(b64);
    var bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    var arr = new Float32Array(bytes.buffer);
    return arr; // 长度 n*dim，行主序
  }

  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

  /**
   * 在嵌入上训练逻辑回归头（标准化 + L2 + 梯度下降 + EER 阈值）
   * E: Float32Array(n*dim), y: Array(0/1)
   * 返回 { W, b, threshold, metrics }
   */
  function trainHead(E, y, n, dim, opts) {
    opts = opts || {};
    var lr = opts.lr || 0.05, l2 = opts.l2 || 0.001, epochs = opts.epochs || 400;

    // 标准化（用全部数据的均值方差）
    var mu = new Float32Array(dim), sd = new Float32Array(dim);
    for (var i = 0; i < n; i++) for (var j = 0; j < dim; j++) mu[j] += E[i * dim + j];
    for (var j2 = 0; j2 < dim; j2++) mu[j2] /= n;
    for (var i2 = 0; i2 < n; i2++) for (var j3 = 0; j3 < dim; j3++) {
      var d = E[i2 * dim + j3] - mu[j3]; sd[j3] += d * d;
    }
    for (var j4 = 0; j4 < dim; j4++) sd[j4] = Math.sqrt(sd[j4] / n) + 1e-8;

    var W = new Float32Array(dim), b = 0;
    var lossHistory = [];
    for (var ep = 0; ep < epochs; ep++) {
      var gW = new Float32Array(dim), gb = 0, loss = 0;
      for (var i3 = 0; i3 < n; i3++) {
        var z = b;
        for (var j5 = 0; j5 < dim; j5++) z += W[j5] * (E[i3 * dim + j5] - mu[j5]) / sd[j5];
        var p = sigmoid(z), err = p - y[i3];
        loss += -(y[i3] * Math.log(p + 1e-12) + (1 - y[i3]) * Math.log(1 - p + 1e-12));
        for (var j6 = 0; j6 < dim; j6++) gW[j6] += err * (E[i3 * dim + j6] - mu[j6]) / sd[j6];
        gb += err;
      }
      lossHistory.push(loss / n);
      for (var j7 = 0; j7 < dim; j7++) W[j7] -= lr * (gW[j7] / n + l2 * W[j7]);
      b -= lr * gb / n;
    }

    // EER 阈值
    var probs = new Float32Array(n);
    for (var i4 = 0; i4 < n; i4++) {
      var z2 = b;
      for (var j8 = 0; j8 < dim; j8++) z2 += W[j8] * (E[i4 * dim + j8] - mu[j8]) / sd[j8];
      probs[i4] = sigmoid(z2);
    }
    var bestT = 0.5, bestD = 9;
    for (var t = 0.02; t < 0.99; t += 0.005) {
      var fp = 0, fn = 0, tp = 0, tn = 0;
      for (var i5 = 0; i5 < n; i5++) {
        var p = probs[i5] >= t ? 1 : 0;
        if (p === 1 && y[i5] === 1) tp++; else if (p === 1) fp++;
        else if (y[i5] === 1) fn++; else tn++;
      }
      var fmr = fp / Math.max(1, fp + tn), fnmr = fn / Math.max(1, fn + tp);
      var dd = Math.abs(fmr - fnmr);
      if (dd < bestD) { bestD = dd; bestT = t; }
    }
    var fp2 = 0, fn2 = 0, tp2 = 0, tn2 = 0;
    for (var i6 = 0; i6 < n; i6++) {
      var p2 = probs[i6] >= bestT ? 1 : 0;
      if (p2 === 1 && y[i6] === 1) tp2++; else if (p2 === 1) fp2++;
      else if (y[i6] === 1) fn2++; else tn2++;
    }
    return {
      W: Array.from(W), b: b, mu: Array.from(mu), sd: Array.from(sd),
      threshold: bestT,
      metrics: {
        accuracy: (tp2 + tn2) / n,
        fmr: fp2 / Math.max(1, fp2 + tn2),
        fnmr: fn2 / Math.max(1, fn2 + tp2),
      },
      lossHistory: lossHistory,
      nSamples: n,
    };
  }

  /** 用训练好的头做预测（嵌入 → 概率），内部做标准化 */
  function predictWithHead(emb, head) {
    var z = head.b;
    for (var j = 0; j < head.W.length; j++) z += head.W[j] * (emb[j] - head.mu[j]) / head.sd[j];
    return sigmoid(z);
  }

  global.CNNHead = { decodeEmb: decodeEmb, trainHead: trainHead, predictWithHead: predictWithHead };
})(typeof window !== 'undefined' ? window : globalThis);
