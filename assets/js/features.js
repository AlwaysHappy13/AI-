/* ============================================================
 * features.js — 图像特征提取器
 * 从图片中提取 24 维统计特征，作为鉴伪模型的输入。
 * 全部在浏览器本地用 Canvas 计算，不上传任何数据。
 * ============================================================ */
(function (global) {
  'use strict';

  var FEATURE_NAMES = [
    '亮度均值', '亮度方差', '亮度偏度',
    '红色均值', '绿色均值', '蓝色均值',
    '红绿相关', '绿蓝相关', '红蓝相关',
    '边缘密度', '边缘强度', '水平梯度',
    '垂直梯度', '高频能量', '低频能量',
    '局部噪声', '噪声一致性', '像素平滑度',
    '暗像素占比', '亮像素占比', '饱和度均值',
    '饱和度方差', '色相离散度', '对比度'
  ];

  var SIZE = 96; // 归一化采样尺寸

  function loadImage(file) {
    return new Promise(function (resolve, reject) {
      var url = URL.createObjectURL(file);
      var img = new Image();
      img.onload = function () {
        URL.revokeObjectURL(url);
        resolve(img);
      };
      img.onerror = function () {
        URL.revokeObjectURL(url);
        reject(new Error('无法读取图片: ' + file.name));
      };
      img.src = url;
    });
  }

  function getImageData(img) {
    var canvas = document.createElement('canvas');
    canvas.width = SIZE;
    canvas.height = SIZE;
    var ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, SIZE, SIZE);
    return ctx.getImageData(0, 0, SIZE, SIZE).data;
  }

  function mean(arr) {
    var s = 0;
    for (var i = 0; i < arr.length; i++) s += arr[i];
    return arr.length ? s / arr.length : 0;
  }

  function variance(arr, m) {
    if (m === undefined) m = mean(arr);
    var s = 0;
    for (var i = 0; i < arr.length; i++) { var d = arr[i] - m; s += d * d; }
    return arr.length ? s / arr.length : 0;
  }

  function correlation(a, b) {
    var n = Math.min(a.length, b.length);
    if (!n) return 0;
    var ma = mean(a), mb = mean(b);
    var num = 0, da = 0, db = 0;
    for (var i = 0; i < n; i++) {
      var x = a[i] - ma, y = b[i] - mb;
      num += x * y; da += x * x; db += y * y;
    }
    var den = Math.sqrt(da * db);
    return den > 1e-8 ? num / den : 0;
  }

  function rgbToHsl(r, g, b) {
    r /= 255; g /= 255; b /= 255;
    var mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    var h = 0, s = 0, l = (mx + mn) / 2;
    var d = mx - mn;
    if (d > 1e-8) {
      s = l > 0.5 ? d / (2 - mx - mn) : d / (mx + mn);
      if (mx === r) h = ((g - b) / d + (g < b ? 6 : 0));
      else if (mx === g) h = (b - r) / d + 2;
      else h = (r - g) / d + 4;
      h /= 6;
    }
    return { h: h, s: s, l: l };
  }

  function extractFromPixels(data) {
    var n = data.length / 4;
    var lum = new Float64Array(n);
    var rArr = new Float64Array(n), gArr = new Float64Array(n), bArr = new Float64Array(n);
    var sat = new Float64Array(n), hue = new Float64Array(n);
    var dark = 0, bright = 0;

    for (var i = 0; i < n; i++) {
      var r = data[i * 4], g = data[i * 4 + 1], b = data[i * 4 + 2];
      var l = 0.299 * r + 0.587 * g + 0.114 * b;
      lum[i] = l;
      rArr[i] = r; gArr[i] = g; bArr[i] = b;
      var hsl = rgbToHsl(r, g, b);
      sat[i] = hsl.s; hue[i] = hsl.h;
      if (l < 60) dark++;
      if (l > 200) bright++;
    }

    var mLum = mean(lum);
    var vLum = variance(lum, mLum);
    var sd = Math.sqrt(vLum);
    // 偏度
    var skew = 0;
    if (sd > 1e-8) {
      var s3 = 0;
      for (var i2 = 0; i2 < n; i2++) { var t = (lum[i2] - mLum) / sd; s3 += t * t * t; }
      skew = s3 / n;
    }

    // 梯度 / 边缘（3x3 简化：用相邻像素差分）
    var edgeCount = 0, edgeSum = 0, gxSum = 0, gySum = 0, highFreq = 0, lowFreq = 0;
    var noiseDiff = 0, noiseCount = 0, smooth = 0;
    for (var y = 1; y < SIZE - 1; y++) {
      for (var x = 1; x < SIZE - 1; x++) {
        var idx = y * SIZE + x;
        var gx = lum[idx + 1] - lum[idx - 1];
        var gy = lum[idx + SIZE] - lum[idx - SIZE];
        var mag = Math.sqrt(gx * gx + gy * gy);
        gxSum += Math.abs(gx);
        gySum += Math.abs(gy);
        edgeSum += mag;
        if (mag > 40) edgeCount++;
        // 高频 = 与 3x3 均值的偏离；低频 = 3x3 均值
        var nb = (lum[idx - SIZE - 1] + lum[idx - SIZE] + lum[idx - SIZE + 1] +
                  lum[idx - 1] + lum[idx] + lum[idx + 1] +
                  lum[idx + SIZE - 1] + lum[idx + SIZE] + lum[idx + SIZE + 1]) / 9;
        highFreq += Math.abs(lum[idx] - nb);
        lowFreq += nb;
        // 局部噪声：二阶差分（AI 生成图常见的平滑痕迹）
        var lap = Math.abs(4 * lum[idx] - lum[idx - 1] - lum[idx + 1] - lum[idx - SIZE] - lum[idx + SIZE]);
        noiseDiff += lap;
        noiseCount++;
        smooth += Math.abs(mag);
      }
    }
    var cells = (SIZE - 2) * (SIZE - 2);
    var mLow = lowFreq / cells;

    // 噪声一致性：局部噪声的空间方差（真实照片噪声更随机，AI 图更均匀）
    var noiseVals = [];
    for (var y2 = 2; y2 < SIZE - 2; y2 += 3) {
      for (var x2 = 2; x2 < SIZE - 2; x2 += 3) {
        var id = y2 * SIZE + x2;
        var lv = Math.abs(4 * lum[id] - lum[id - 1] - lum[id + 1] - lum[id - SIZE] - lum[id + SIZE]);
        noiseVals.push(lv);
      }
    }

    var satMean = mean(sat);
    // 色相离散度：用圆Stats
    var hx = 0, hy = 0;
    for (var i3 = 0; i3 < n; i3++) {
      var ang = hue[i3] * 2 * Math.PI;
      hx += Math.cos(ang); hy += Math.sin(ang);
    }
    hx /= n; hy /= n;
    var hueDispersion = 1 - Math.sqrt(hx * hx + hy * hy); // 0=集中, 1=分散

    return [
      mLum,                                   // 1 亮度均值
      vLum,                                   // 2 亮度方差
      skew,                                   // 3 亮度偏度
      mean(rArr),                             // 4 红色均值
      mean(gArr),                             // 5 绿色均值
      mean(bArr),                             // 6 蓝色均值
      correlation(rArr, gArr),                // 7 红绿相关
      correlation(gArr, bArr),                // 8 绿蓝相关
      correlation(rArr, bArr),                // 9 红蓝相关
      edgeCount / n,                          // 10 边缘密度
      edgeSum / cells,                        // 11 边缘强度
      gxSum / cells,                          // 12 水平梯度
      gySum / cells,                          // 13 垂直梯度
      highFreq / cells,                       // 14 高频能量
      mLow,                                   // 15 低频能量
      noiseDiff / cells,                      // 16 局部噪声
      variance(noiseVals),                    // 17 噪声一致性
      smooth / cells,                         // 18 像素平滑度
      dark / n,                               // 19 暗像素占比
      bright / n,                             // 20 亮像素占比
      satMean,                                // 21 饱和度均值
      variance(sat, satMean),                 // 22 饱和度方差
      hueDispersion,                          // 23 色相离散度
      mLow > 0 ? highFreq / mLow : 0          // 24 对比度
    ];
  }

  function extractFromFile(file) {
    return loadImage(file).then(function (img) {
      var data = getImageData(img);
      return extractFromPixels(data);
    });
  }

  // 生成"内置示例数据"：用 Canvas 程序化生成两类有区分度的特征向量
  // 真人图倾向：噪声较高、颜色相关性自然分布、边缘适中
  // AI 图倾向：噪声较低（平滑）、通道相关性偏高、高频能量低
  function generateDemoSample(isFake, seed) {
    var rand = mulberry32(seed);
    function gauss() {
      var u = 0, v = 0;
      while (u === 0) u = rand();
      while (v === 0) v = rand();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    }
    var noiseBase = isFake ? 1.6 : 5.2;
    var hfBase = isFake ? 3.0 : 7.5;
    var corrBase = isFake ? 0.88 : 0.62;
    var edgeBase = isFake ? 0.04 : 0.075;
    return [
      118 + gauss() * 22,          // 亮度均值
      1800 + gauss() * 480,        // 亮度方差
      gauss() * 0.35,              // 偏度
      122 + gauss() * 28,          // 红均值
      116 + gauss() * 26,          // 绿均值
      110 + gauss() * 30,          // 蓝均值
      corrBase + gauss() * 0.06,   // 红绿相关
      corrBase - 0.05 + gauss() * 0.06, // 绿蓝相关
      corrBase - 0.02 + gauss() * 0.07, // 红蓝相关
      Math.max(0, edgeBase + gauss() * 0.01), // 边缘密度
      14 + gauss() * 4,            // 边缘强度
      9 + gauss() * 3,             // 水平梯度
      8.5 + gauss() * 3,           // 垂直梯度
      Math.max(0, hfBase + gauss() * 1.6),  // 高频能量
      105 + gauss() * 18,          // 低频能量
      Math.max(0, noiseBase + gauss() * 1.0), // 局部噪声
      isFake ? 1.2 + gauss() * 0.4 : 3.4 + gauss() * 0.9, // 噪声一致性
      10 + gauss() * 3,            // 像素平滑度
      0.08 + gauss() * 0.03,       // 暗像素占比
      0.12 + gauss() * 0.04,       // 亮像素占比
      0.4 + gauss() * 0.08,        // 饱和度均值
      0.05 + gauss() * 0.02,       // 饱和度方差
      0.3 + gauss() * 0.06,        // 色相离散度
      Math.max(0, 0.06 + gauss() * 0.015) // 对比度
    ];
  }

  function mulberry32(a) {
    return function () {
      a |= 0; a = a + 0x6D2B79F5 | 0;
      var t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  global.FeatureExtractor = {
    FEATURE_NAMES: FEATURE_NAMES,
    extractFromFile: extractFromFile,
    generateDemoSample: generateDemoSample
  };
})(window);
