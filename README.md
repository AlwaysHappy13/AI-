# AI 鉴伪实验室 // AI FORGERY DETECTOR

赛博朋克风格的 AI 图片鉴伪应用。**内置一个已训练好的高精度模型，打开网站即可检测**；用户也可以继续上传新图片做增量训练，实时观察 FMR / FNMR 与鉴伪依据的变化。所有计算都在浏览器本地完成，图片不会上传。

## 在线访问

**网站地址：<https://AlwaysHappy13.github.io/AI-/>**

主站入口：<https://AlwaysHappy13.github.io/My-website/>

## 核心特性

- **开箱即用**：内置预训练模型，无需用户先收集数据训练，打开即可检测
- **经过验证的准确率**：869 张真人/AI 原图训练，**原图级隔离独立测试准确率 97.1%**（FMR 2.3% / FNMR 3.6%）。同一张图的增强副本不会同时出现在训练集与测试集，避免数据泄漏
- **增量训练**：上传新图片后，在内置基线数据上继续训练，模型会更新鉴伪依据并刷新指标
- **53 维图像特征**：颜色统计、频域 DCT 伪影、噪声残差、纹理（LBP/梯度）等 — 专门针对 AI 生成痕迹
- **训练/推理一致**：浏览器与离线训练共用 `features_core.js`，确保模型权重正确迁移
- **纯本地计算**：所有图片处理与训练都在浏览器完成，图片不会上传
- **实时指标**：FMR、FNMR、Accuracy、EER + 特征权重可视化 + 损失曲线

## 数据集与训练

- **真人图**：469 张，来自 Pexels 人像、Unsplash 人像、xsgames、randomuser 四个来源（128~400px）
- **AI 图**：406 张，主要来自 StyleGAN 生成的不存在人脸（thispersondoesnotexist.com）
- **增强**：每张图做水平翻转；统一由同一缩放函数处理到 96×96
- **验证划分**：按「原始图片」分组隔离（原图与其翻转副本绑定在一起），杜绝跨集泄漏；173 张原图从未参与训练
- **结果**：独立测试准确率 97.1%，FMR 2.3%，FNMR 3.6%，EER 2.9%（阈值 0.59）
- 训练脚本见 `training-data/work/build_final_model.js`；`training-data/` 下的原始数据因体积较大不随网站部署

> 说明：早前版本显示的「100%」是因训练/测试数据分辨率不一致导致的假象（真人 128px vs AI 1024px），模型学到的是分辨率差异而非真伪特征。扩大数据并做严格隔离后，真实准确率回落到约 97%，这是可信指标。跨生成器泛化（如 Midjourney、扩散模型生成的图）仍具挑战，可通过增量训练持续改善。

## 指标定义

| 指标 | 含义 | 说明 |
|---|---|---|
| FMR | False Match Rate | 真人图被误判为 AI 生成图的比例 |
| FNMR | False Non-Match Rate | AI 生成图被误判为真人图的比例 |
| Accuracy | 准确率 | 测试集上正确分类的比例 |
| EER | Equal Error Rate | FMR 与 FNMR 的平均值，越低越好 |

## 使用方法

1. 打开网站，模型自动加载，到「单图检测」上传任意图片即可看到 AI 生成概率
2. 想让模型学习新数据：到「训练实验室」分别上传真人图和 AI 图
3. 点击「开始增量训练」，观察指标与鉴伪依据的变化
4. 点击「恢复内置模型」可随时回到基线状态

## 技术栈

纯 HTML / CSS / JavaScript，零运行时外部依赖。模型为纯 JS 逻辑回归（标准化 + L2 正则 + 梯度下降 + EER 阈值搜索）。核心脚本：

- `assets/js/features_core.js` — 统一 53 维特征提取（UMD，浏览器/Node 共用）
- `assets/js/pretrained_model.js` — 预训练模型权重与基线指标（自动生成）
- `assets/js/base_features.js` — 内置基线训练特征，用于增量训练（自动生成）
- `assets/js/features.js` — 浏览器图片解码包装
- `assets/js/app.js` — 应用逻辑（检测、增量训练、可视化）

## 部署信息

本仓库已开启 GitHub Pages，从 `main` 分支根目录部署。如需重新配置：Settings → Pages → Source 选 `Deploy from a branch`，Branch 选 `main` / `(root)`，保存。
