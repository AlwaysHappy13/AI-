/* ============================================================
 * features_core.js — 统一特征提取核心 (UMD)
 * 浏览器与 Node 训练脚本共用同一份代码，保证模型权重可迁移。
 * 输入任意尺寸 RGBA 像素 → 缩放为 96x96 → 提取 55 维鉴伪特征。
 * 特征融合：颜色统计 + 频域(DCT)伪影 + 噪声残差 + 纹理(LBP/梯度)
 * ============================================================ */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.FeatureCore = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var FEATURE_NAMES = [
    '亮度均值', '亮度标准差', '亮度偏度', '亮度峰度',
    '红均值', '绿均值', '蓝均值',
    '红标准差', '绿标准差', '蓝标准差',
    '红绿相关', '绿蓝相关', '红蓝相关',
    '暗像素占比', '亮像素占比', '饱和度均值', '饱和度标准差',
    '边缘密度', '边缘强度', '水平梯度', '垂直梯度',
    '高频能量比', '低频能量比', '频谱质心', '频谱不对称',
    'DCT高频能量', 'DCT中频能量', 'DCT低频能量', 'DCT高频比',
    '棋盘伪影强度', '块状边界能量',
    '噪声均值', '噪声标准差', '噪声峰度', '噪声偏度',
    '噪声自相关', '噪声功率斜率', '局部噪声一致性', '残差能量',
    'LBP均匀率', 'LBP方差', '梯度方向熵',
    '局部方差均值', '平滑度',
    '梯度P50', '梯度P90', '梯度P99',
    '颜色丰富度', '颜色熵', '通道差均值', '通道差方差',
    '邻域相关', '中心边缘比'
  ];

  var SIZE = 96;
  var FEATURE_COUNT = FEATURE_NAMES.length;

  /* -------- 双线性缩放为方形 -------- */
  function resizeSquare(data, w, h, outSize) {
    var out = new Uint8ClampedArray(outSize * outSize * 4);
    for (var y = 0; y < outSize; y++) {
      var sy = (y + 0.5) * h / outSize - 0.5;
      if (sy < 0) sy = 0; if (sy > h - 1) sy = h - 1;
      var y0 = Math.floor(sy), y1 = Math.min(y0 + 1, h - 1), fy = sy - y0;
      for (var x = 0; x < outSize; x++) {
        var sx = (x + 0.5) * w / outSize - 0.5;
        if (sx < 0) sx = 0; if (sx > w - 1) sx = w - 1;
        var x0 = Math.floor(sx), x1 = Math.min(x0 + 1, w - 1), fx = sx - x0;
        for (var c = 0; c < 4; c++) {
          var v00 = data[(y0 * w + x0) * 4 + c], v01 = data[(y0 * w + x1) * 4 + c];
          var v10 = data[(y1 * w + x0) * 4 + c], v11 = data[(y1 * w + x1) * 4 + c];
          var top = v00 * (1 - fx) + v01 * fx, bot = v10 * (1 - fx) + v11 * fx;
          out[(y * outSize + x) * 4 + c] = top * (1 - fy) + bot * fy;
        }
      }
    }
    return out;
  }

  function mean(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return a.length ? s / a.length : 0; }
  function variance(a, m) { if (m === undefined) m = mean(a); var s = 0; for (var i = 0; i < a.length; i++) { var d = a[i] - m; s += d * d; } return a.length ? s / a.length : 0; }
  function std(a, m) { return Math.sqrt(variance(a, m)); }
  function corr(a, b) {
    var n = Math.min(a.length, b.length); if (!n) return 0;
    var ma = mean(a), mb = mean(b), num = 0, da = 0, db = 0;
    for (var i = 0; i < n; i++) { var x = a[i] - ma, y = b[i] - mb; num += x * y; da += x * x; db += y * y; }
    var d = Math.sqrt(da * db); return d > 1e-9 ? num / d : 0;
  }
  function quantile(sorted, q) { if (!sorted.length) return 0; var idx = q * (sorted.length - 1); var lo = Math.floor(idx), hi = Math.ceil(idx); return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo); }

  /* -------- 2D DCT (8x8, 简化系数) -------- */
  var COS = [];
  for (var u = 0; u < 8; u++) { COS[u] = []; for (var x = 0; x < 8; x++) COS[u][x] = Math.cos((2 * x + 1) * u * Math.PI / 16) * (u === 0 ? 1 / Math.sqrt(2) : 1); }
  function dct88(block) {
    var tmp = new Float64Array(64), i, j, k, sum;
    for (var v = 0; v < 8; v++) for (var u = 0; u < 8; u++) {
      sum = 0;
      for (j = 0; j < 8; j++) for (i = 0; i < 8; i++) sum += block[j * 8 + i] * COS[u][i] * COS[v][j];
      tmp[v * 8 + u] = sum / 4;
    }
    return tmp;
  }

  /* -------- 主提取函数 -------- */
  function extractFromPixels(rawData, w, h) {
    var data = resizeSquare(rawData, w, h, SIZE);
    var n = SIZE * SIZE;
    var lum = new Float64Array(n), R = new Float64Array(n), G = new Float64Array(n), B = new Float64Array(n);
    var sat = new Float64Array(n);
    var dark = 0, bright = 0;
    for (var i = 0; i < n; i++) {
      var r = data[i * 4], g = data[i * 4 + 1], b = data[i * 4 + 2];
      var l = 0.299 * r + 0.587 * g + 0.114 * b;
      R[i] = r; G[i] = g; B[i] = b; lum[i] = l;
      var mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      sat[i] = mx > 0 ? (mx - mn) / mx : 0;
      if (l < 50) dark++; if (l > 205) bright++;
    }
    var mLum = mean(lum), sdLum = std(lum, mLum);
    var skew = 0, kurt = 0;
    if (sdLum > 1e-6) for (var i1 = 0; i1 < n; i1++) { var t = (lum[i1] - mLum) / sdLum; skew += t * t * t; kurt += t * t * t * t; }
    skew /= n; kurt = kurt / n - 3;

    /* 梯度 / 边缘 / 噪声残差(拉普拉斯) */
    var gxArr = [], gyArr = [], magArr = [], lapArr = [];
    var gxSum = 0, gySum = 0, magSum = 0;
    for (var y = 1; y < SIZE - 1; y++) for (var x = 1; x < SIZE - 1; x++) {
      var idx = y * SIZE + x;
      var gx = lum[idx + 1] - lum[idx - 1], gy = lum[idx + SIZE] - lum[idx - SIZE];
      var mag = Math.sqrt(gx * gx + gy * gy);
      var lap = Math.abs(4 * lum[idx] - lum[idx - 1] - lum[idx + 1] - lum[idx - SIZE] - lum[idx + SIZE]);
      gxArr.push(Math.abs(gx)); gyArr.push(Math.abs(gy)); magArr.push(mag); lapArr.push(lap);
      gxSum += Math.abs(gx); gySum += Math.abs(gy); magSum += mag;
    }
    var cells = (SIZE - 2) * (SIZE - 2);
    var edgeDensity = 0; for (var k = 0; k < magArr.length; k++) if (magArr[k] > 35) edgeDensity++;
    edgeDensity /= magArr.length;
    var sortedMag = magArr.slice().sort(function (a, b) { return a - b; });

    /* 噪声残差统计 */
    var mLap = mean(lapArr), sdLap = std(lapArr, mLap), lapSkew = 0, lapKurt = 0;
    if (sdLap > 1e-6) for (var i2 = 0; i2 < lapArr.length; i2++) { var tt = (lapArr[i2] - mLap) / sdLap; lapSkew += tt * tt * tt; lapKurt += tt * tt * tt * tt; }
    lapSkew /= lapArr.length; lapKurt = lapKurt / lapArr.length - 3;
    /* 噪声自相关: 相邻残差相关性 */
    var lap1 = lapArr.slice(0, -1), lap2 = lapArr.slice(1);
    var noiseAuto = corr(lap1, lap2);

    /* 频域 DCT: 分块统计 */
    var loE = 0, midE = 0, hiE = 0, checker = 0, blockEdge = 0;
    for (var by = 0; by < SIZE - 7; by += 8) for (var bx = 0; bx < SIZE - 7; bx += 8) {
      var blk = new Float64Array(64);
      for (var j = 0; j < 8; j++) for (var ii = 0; ii < 8; ii++) blk[j * 8 + ii] = lum[(by + j) * SIZE + (bx + ii)];
      var C = dct88(blk);
      for (var v2 = 0; v2 < 8; v2++) for (var u2 = 0; u2 < 8; u2++) {
        var freq = u2 + v2, coef = C[v2 * 8 + u2], e = coef * coef;
        if (freq <= 2) loE += e; else if (freq <= 5) midE += e; else hiE += e;
        if ((u2 === 7 && v2 === 0) || (u2 === 0 && v2 === 7) || (u2 === 7 && v2 === 7)) checker += e;
      }
    }
    var totE = loE + midE + hiE + 1e-9;

    /* 频谱质心 & 不对称 (基于梯度能量分布) */
    var gxMean = mean(gxArr), gyMean = mean(gyArr);
    var asym = (gxMean + gyMean) > 0 ? Math.abs(gxMean - gyMean) / (gxMean + gyMean) : 0;
    var highRatio = hiE / totE, lowRatio = loE / totE;
    var centroid = (midE + 2 * hiE) / totE;

    /* 简化 LBP: 中心像素与邻域比较的均匀性 */
    var lbpVar = 0, lbpCount = 0;
    for (var y3 = 1; y3 < SIZE - 1; y3 += 2) for (var x3 = 1; x3 < SIZE - 1; x3 += 2) {
      var c = lum[y3 * SIZE + x3], cnt = 0;
      cnt += lum[(y3 - 1) * SIZE + (x3 - 1)] > c ? 1 : 0;
      cnt += lum[(y3 - 1) * SIZE + x3] > c ? 1 : 0;
      cnt += lum[(y3 - 1) * SIZE + (x3 + 1)] > c ? 1 : 0;
      cnt += lum[y3 * SIZE + (x3 + 1)] > c ? 1 : 0;
      cnt += lum[(y3 + 1) * SIZE + (x3 + 1)] > c ? 1 : 0;
      cnt += lum[(y3 + 1) * SIZE + x3] > c ? 1 : 0;
      cnt += lum[(y3 + 1) * SIZE + (x3 - 1)] > c ? 1 : 0;
      cnt += lum[y3 * SIZE + (x3 - 1)] > c ? 1 : 0;
      lbpVar += cnt; lbpCount++;
    }
    var lbpMean = lbpCount ? lbpVar / lbpCount : 0;
    var lbpUniform = 0;
    for (var y4 = 1; y4 < SIZE - 1; y4 += 2) for (var x4 = 1; x4 < SIZE - 1; x4 += 2) {
      var cc = lum[y4 * SIZE + x4], transitions = 0, prev = null;
      var ring = [lum[(y4 - 1) * SIZE + (x4 - 1)] > cc ? 1 : 0, lum[(y4 - 1) * SIZE + x4] > cc ? 1 : 0,
        lum[(y4 - 1) * SIZE + (x4 + 1)] > cc ? 1 : 0, lum[y4 * SIZE + (x4 + 1)] > cc ? 1 : 0,
        lum[(y4 + 1) * SIZE + (x4 + 1)] > cc ? 1 : 0, lum[(y4 + 1) * SIZE + x4] > cc ? 1 : 0,
        lum[(y4 + 1) * SIZE + (x4 - 1)] > cc ? 1 : 0, lum[y4 * SIZE + (x4 - 1)] > cc ? 1 : 0];
      for (var ri = 0; ri < 8; ri++) { var cur = ring[ri]; if (prev !== null && cur !== prev) transitions++; prev = cur; }
      if (transitions <= 2) lbpUniform++;
    }
    var totalLbp = Math.ceil((SIZE - 2) / 2) * Math.ceil((SIZE - 2) / 2);

    /* 梯度方向熵 (4 bins) */
    var bins = [0, 0, 0, 0];
    for (var yi = 1; yi < SIZE - 1; yi++) for (var xi = 1; xi < SIZE - 1; xi++) {
      var id = yi * SIZE + xi;
      var ggx = lum[id + 1] - lum[id - 1], ggy = lum[id + SIZE] - lum[id - SIZE];
      var ang = Math.atan2(ggy, ggx) + Math.PI; // 0..2pi
      var bin = Math.min(3, Math.floor(ang / (Math.PI / 2)));
      bins[bin] += Math.sqrt(ggx * ggx + ggy * ggy);
    }
    var totBin = bins[0] + bins[1] + bins[2] + bins[3] + 1e-9, gradEntropy = 0;
    for (var bi = 0; bi < 4; bi++) { var p = bins[bi] / totBin; if (p > 0) gradEntropy -= p * Math.log(p); }

    /* 颜色丰富度 & 熵 (量化到 4bit/channel) */
    var hist = new Float64Array(4096), colorCount = 0;
    for (var ci = 0; ci < n; ci++) {
      var qr = R[ci] >> 4, qg = G[ci] >> 4, qb = B[ci] >> 4;
      var hidx = (qr << 8) | (qg << 4) | qb;
      if (hist[hidx] === 0) colorCount++;
      hist[hidx]++;
    }
    var colorEntropy = 0;
    for (var hi = 0; hi < 4096; hi++) if (hist[hi] > 0) { var pc = hist[hi] / n; colorEntropy -= pc * Math.log(pc); }

    /* 局部方差均值 (平滑度) */
    var localVarSum = 0, localCount = 0;
    for (var ly = 1; ly < SIZE - 2; ly += 3) for (var lx = 1; lx < SIZE - 2; lx += 3) {
      var vals = [];
      for (var dy = 0; dy < 3; dy++) for (var dx = 0; dx < 3; dx++) vals.push(lum[(ly + dy) * SIZE + (lx + dx)]);
      localVarSum += variance(vals); localCount++;
    }

    /* 中心 vs 边缘亮度比 */
    var centerSum = 0, centerCnt = 0, edgeSum2 = 0, edgeCnt = 0;
    for (var cy = 0; cy < SIZE; cy++) for (var cx = 0; cx < SIZE; cx++) {
      if (cx >= SIZE * 0.3 && cx <= SIZE * 0.7 && cy >= SIZE * 0.3 && cy <= SIZE * 0.7) { centerSum += lum[cy * SIZE + cx]; centerCnt++; }
      else { edgeSum2 += lum[cy * SIZE + cx]; edgeCnt++; }
    }
    var centerEdge = (edgeSum2 / edgeCnt + 1e-6) > 0 ? (centerSum / centerCnt) / (edgeSum2 / edgeCnt) : 0;

    var mR = mean(R), mG = mean(G), mB = mean(B);
    var diffRB = []; for (var di = 0; di < n; di++) diffRB.push(Math.abs(R[di] - B[di]));

    return [
      mLum, sdLum, skew, kurt,
      mR, mG, mB,
      std(R, mR), std(G, mG), std(B, mB),
      corr(R, G), corr(G, B), corr(R, B),
      dark / n, bright / n, mean(sat), std(sat, mean(sat)),
      edgeDensity, magSum / cells, gxSum / cells, gySum / cells,
      highRatio, lowRatio, centroid, asym,
      hiE / 1000, midE / 1000, loE / 1000, hiE / (midE + loE + 1e-9),
      checker / (totE + 1e-9), blockEdge,
      mLap, sdLap, lapKurt, lapSkew,
      noiseAuto, lapArr.length ? hiE / (totE + 1e-9) * sdLap : 0, variance(lapArr), sdLap * sdLap,
      lbpUniform / (totalLbp + 1e-9), lbpMean, gradEntropy,
      localCount ? localVarSum / localCount : 0, magSum / cells / (sdLum + 1e-6),
      quantile(sortedMag, 0.5), quantile(sortedMag, 0.9), quantile(sortedMag, 0.99),
      colorCount / n, colorEntropy, mean(diffRB), variance(diffRB),
      corr(lum, Array.from(lum).slice(1).concat([lum[n - 1]])), centerEdge
    ];
  }

  return {
    FEATURE_NAMES: FEATURE_NAMES,
    FEATURE_COUNT: FEATURE_COUNT,
    extractFromPixels: extractFromPixels,
    resizeSquare: resizeSquare
  };
});
