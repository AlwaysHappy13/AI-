/* ============================================================
 * features.js — 浏览器端特征提取包装器
 * 调用与训练完全相同的 features_core.js，保证模型权重正确迁移。
 * 图片在浏览器本地解码，经 Canvas 得到 RGBA 像素后提取 53 维特征。
 * ============================================================ */
(function (global) {
  'use strict';

  var Core = global.FeatureCore;

  function loadImage(file) {
    return new Promise(function (resolve, reject) {
      var url = URL.createObjectURL(file);
      var img = new Image();
      img.onload = function () { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = function () { URL.revokeObjectURL(url); reject(new Error('无法读取图片: ' + (file.name || 'unknown'))); };
      img.src = url;
    });
  }

  function getImageData(img) {
    /* 使用图片原始尺寸解码，与训练时(jpeg-js 原始尺寸)完全一致；
       缩放由 core.resizeSquare 统一处理，保证特征分布匹配预训练模型 */
    var w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
    var canvas = document.createElement('canvas');
    canvas.width = w; canvas.height = h;
    var ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, w, h);
    return { data: ctx.getImageData(0, 0, w, h).data, width: w, height: h };
  }

  function extractFromFile(file) {
    return loadImage(file).then(function (img) {
      var im = getImageData(img);
      return Core.extractFromPixels(im.data, im.width, im.height);
    });
  }

  /* 生成演示样本（保留旧接口，用于"体验增量训练"按钮） */
  function generateDemoSample(isFake, seed) {
    var rand = mulberry32(seed);
    function gauss() {
      var u = 0, v = 0;
      while (u === 0) u = rand(); while (v === 0) v = rand();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    }
    var base = isFake ? 1.0 : 0.0;
    var f = new Array(Core.FEATURE_COUNT);
    for (var i = 0; i < f.length; i++) {
      var scale = 1 + Math.abs(i % 7);
      f[i] = (base ? gauss() * scale * 0.6 + scale * 0.9 : gauss() * scale * 0.6) + (i % 5);
    }
    return f;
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
    FEATURE_NAMES: Core.FEATURE_NAMES,
    FEATURE_COUNT: Core.FEATURE_COUNT,
    extractFromFile: extractFromFile,
    generateDemoSample: generateDemoSample
  };
})(window);
