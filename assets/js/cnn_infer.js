/**
 * cnn_infer.js — CNN 浏览器端纯 JS 推理（与 training-data/work/train_cnn_torch.py 同构）
 * 架构: 4×(Conv3×3+ReLU+MaxPool2) → GAP → FC → sigmoid
 * BN 已在导出时折叠进卷积权重，此处无需 BN。
 */
(function (global) {
  'use strict';

  // 3×3 conv, stride=1, pad=1。x: Float32Array(Cin*H*W)
  function conv3x3(x, Cin, H, W, w, b, Cout) {
    var out = new Float32Array(Cout * H * W);
    for (var oc = 0; oc < Cout; oc++) {
      var woc = oc * Cin * 9;
      for (var i = 0; i < H; i++) {
        for (var j = 0; j < W; j++) {
          var acc = b[oc];
          for (var ic = 0; ic < Cin; ic++) {
            var xb = ic * H * W, wb = woc + ic * 9;
            for (var ki = -1; ki <= 1; ki++) {
              var ii = i + ki;
              if (ii < 0 || ii >= H) continue;
              for (var kj = -1; kj <= 1; kj++) {
                var jj = j + kj;
                if (jj < 0 || jj >= W) continue;
                acc += x[xb + ii * W + jj] * w[wb + (ki + 1) * 3 + (kj + 1)];
              }
            }
          }
          out[oc * H * W + i * W + j] = acc;
        }
      }
    }
    return out;
  }

  function relu(x) { for (var i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0; return x; }

  function maxpool2(x, C, H, W) {
    var oh = H >> 1, ow = W >> 1;
    var out = new Float32Array(C * oh * ow);
    for (var c = 0; c < C; c++) {
      var xb = c * H * W, ob = c * oh * ow;
      for (var i = 0; i < oh; i++) for (var j = 0; j < ow; j++) {
        var a = x[xb + (2 * i) * W + 2 * j], b2 = x[xb + (2 * i) * W + 2 * j + 1];
        var cc = x[xb + (2 * i + 1) * W + 2 * j], dd = x[xb + (2 * i + 1) * W + 2 * j + 1];
        out[ob + i * ow + j] = Math.max(a, b2, cc, dd);
      }
    }
    return out;
  }

  /**
   * 输入: Canvas ImageData (64×64, RGBA)
   * 输出: 128 维 GAP 嵌入向量（FC 头之前的特征）
   */
  function embedding(imageData, model) {
    var S = model.size, C = 3;
    var x = new Float32Array(C * S * S);
    var d = imageData.data;
    for (var i = 0; i < S * S; i++) {
      for (var c = 0; c < 3; c++) {
        x[c * S * S + i] = (d[i * 4 + c] / 255 - model.mean[c]) / model.std[c];
      }
    }
    // 首次使用时把嵌套权重展平并缓存
    if (!model._flat) {
      model._flat = model.layers.map(function (l) {
        return { Wf: new Float32Array(flatten(l.W)), b: new Float32Array(l.b) };
      });
    }
    var dims = [[3, 64, 64], [16, 32, 32], [32, 16, 16], [64, 8, 8]];
    var cur = x;
    for (var L = 0; L < 4; L++) {
      var Cin = dims[L][0], H = dims[L][1], W = dims[L][2];
      var lay = model._flat[L];
      var Cout = lay.b.length;
      cur = conv3x3(cur, Cin, H, W, lay.Wf, lay.b, Cout);
      cur = relu(cur);
      cur = maxpool2(cur, Cout, H, W);
    }
    var Cfin = model.fcW.length, fmap = 16; // 4×4
    var gap = new Float32Array(Cfin);
    for (var c2 = 0; c2 < Cfin; c2++) {
      var s = 0, base = c2 * fmap;
      for (var k = 0; k < fmap; k++) s += cur[base + k];
      gap[c2] = s / fmap;
    }
    return gap;
  }

  /** 嵌入向量 + FC 头 → AI 概率 */
  function predictFromEmbedding(emb, fcW, fcB) {
    var z = fcB;
    for (var c = 0; c < fcW.length; c++) z += emb[c] * fcW[c];
    return 1 / (1 + Math.exp(-z));
  }

  /** 输入: 64×64 ImageData; 输出: AI 概率 */
  function predict(imageData, model) {
    return predictFromEmbedding(embedding(imageData, model), model.fcW, model.fcB);
  }

  function flatten(w) {
    // W: [Cout][Cin][3][3] -> flat
    var out = [];
    for (var a = 0; a < w.length; a++)
      for (var b = 0; b < w[a].length; b++)
        for (var c = 0; c < w[a][b].length; c++)
          for (var dd = 0; dd < w[a][b][c].length; dd++) out.push(w[a][b][c][dd]);
    return out;
  }

  /** 从 Image/File 加载为 64×64 ImageData（与训练预处理一致：双线性缩放） */
  function loadImagePixels(fileOrUrl, size) {
    return new Promise(function (resolve, reject) {
      var img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = function () {
        var cv = document.createElement('canvas');
        cv.width = size; cv.height = size;
        var ctx = cv.getContext('2d', { willReadFrequently: true });
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(img, 0, 0, size, size);
        resolve(ctx.getImageData(0, 0, size, size));
      };
      img.onerror = reject;
      if (typeof fileOrUrl === 'string') img.src = fileOrUrl;
      else img.src = URL.createObjectURL(fileOrUrl);
    });
  }

  global.CNNInfer = { predict: predict, embedding: embedding,
    predictFromEmbedding: predictFromEmbedding, loadImagePixels: loadImagePixels };
})(typeof window !== 'undefined' ? window : globalThis);
