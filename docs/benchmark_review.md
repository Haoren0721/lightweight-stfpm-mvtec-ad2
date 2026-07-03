# MVTec AD 2 三套获奖方案 —— 要点与可参考点

> 全量扫描 + 精读笔记(2026-06-23)。覆盖 VAND 4.0 三套方案:**SuperADD**(Best Regular)、**ISVL++**(Regular 亚军)、**SPR**(Best Efficiency)。
> 用途:为本项目(轻量师生蒸馏 + 光照鲁棒,full-shot)提供可复用代码、官方指标/提交协议、对比 baseline 数据。
> 代码位置:`benchmark/{SuperADD,ISVL++,Best Efficiency}/`。**第三方骨干(DINOv3/SAM/HQ-SAM/perception_models/INP-Former/beit)一律跳过**——与轻量师生无关。

---

## 0. 一句话定位三套方案

| 方案 | 范式 | 骨干 | 训练? | SegF1(priv/mixed) | 关键招式 |
|---|---|---|---|---|---|
| **SuperADD** | 记忆库(PatchCore 式) | DINOv3 ViT-H+/16 (~840M) | 训练-free | **57.42 / 54.35** | overlap 分块 + 强度增强 + 特征子采样 + 多向形态学闭合 |
| **ISVL++** | 重建(INP-Former)+ 合成异常 | DINOv3 ViT-H/16 | 训练(只训适配器+seg头) | **58.31 / 53.75** | 1024 滑窗 + 光照增强 + μ+kσ 阈值 + HQ-SAM 精修 |
| **SPR** | 纯视觉零样本(VisualAD) | PE ViT-L/14@336 (冻结) | 训练(轻量适配器) | 23.96 / 24.05(零样本) | 适配器 + 无参 Self-Prototype 重建 + 置信度融合;**107 img/s** |

**共同启示**:① 全部用大基础模型(轻量 CNN 坑全空);② 全部靠**光照/强度增强**抗 mixed-lighting;③ 全部**只从训练集统计**选阈值;④ 全部做**形态学后处理**。我们的差异点 = **真·小骨干师生**。

---

## A. 三篇论文要点

### A1. SuperADD(arXiv:2605.14808)
- **范式**:训练-free,类无关。DINOv3-ViT-H+/16 取第 7/15/23/31 层,建多层记忆库(PatchCore kNN),测试时取到记忆库的最近邻距离做异常分。
- **关键招式**:
  - **Overlap 分块**:640×640 patch、最小重叠 128,patch 起点线性铺开且对齐图像边界(免 padding);重叠区预测取舍后无缝拼回。
  - **特征空间子采样**(非图像级):kNN 打分去近邻冗余,压缩记忆库、提速。
  - **强度增强**:训练图像素 ×[0.8,1.2] 模拟曝光,抗光照。
  - **阈值**:训练集异常分的 **95 分位 × 增益 1.3–1.5**(不碰 test)。
  - **后处理**:多向线状核形态学闭合(16 次,半径 26,0–180° 均布,OR 合并)+ 0.8×阈值 AND 掩码 + 填洞。
- **结果**:TESTpub mean **AUROC0.05=83.93 / F1=62.61**;priv/mixed **57.42 / 54.35**(超 ISVL 53.81)。Can=0.00(缺陷肉眼难见)。mixed 仅掉 ~2 点(can 掉 ~12)。
- **可引用点**:training-free 记忆库在 AD2 上很强且鲁棒;Future work 自己说"**轻量骨干+适配器边缘部署**"是空白 → 替我们背书。

### A2. ISVL++(VAND 4.0 Regular 亚军,58.31/53.75)
- **范式**:重建式(INP-Former,DINOv3 ViT-H/16)+ 残差分割头 + 合成异常监督。一类一模型。
- **关键招式**:
  - **自适应滑窗裁剪**:1024×1024、重叠 0.2、边界对齐、小图复制填充;裁剪块 resize 到 512 进网络;另保留全分辨率原图。
  - **异常合成**:线状(crack/scratch,取自 MVTec AD tile/screw)+ 块状(contamination,取自 AD/VisA/DTD)缺陷,贴到 SAM3 抠出的前景上,每类 1024 张,只训残差 seg 头。
  - **光照增强**(核心鲁棒招):随机曝光+gamma、方向光梯度、阴影/高光、暗角、噪声 → 学光照不变表征。
  - **自适应阈值**:T=μ+kσ(默认 k=5),用合成验证集搜 k*,取 (5+k*)/2;mixed 再叠加光照模拟重搜一轮。
  - **HQ-SAM 精修**:取 top-3 连通域外接框做 box prompt,union 合并。
  - **训练**:StableAdamW,lr 5e-4(recon)/3e-4(seg),batch 8,12 epoch,grad-clip 0.1,warmup-cosine,seg 融合权重 0.03。
- **效率**:**1064 ms/张 @ RTX 4090**(很慢)。
- **可引用点**:光照增强 + 合成异常 + μ+kσ 阈值是抗 mixed-lighting 的有效组合。

### A3. SPR(Best Efficiency,零样本,23.96/24.05)
- **范式**:零样本跨数据集(原版 MVTec AD 上训、AD2 只测)。基于 VisualAD:冻结 PE ViT-L/14@336 + 两个可学习 token(anomaly/normal)+ Spatial-Aware Cross-Attention(SCA)+ 逐层 Self-Alignment MLP(SAF)。
- **关键招式**:推理期加**无参 Self-Prototype Reconstruction**(从测试图自身聚 12 个原型、5 次迭代,残差 L2 当辅助异常分),置信度(峰均比)动态加权融合;单一全局静态阈值。
- **效率**:**107.62 img/s @ 5090**,只更新少量外挂参数 → "高效"= 参数高效,非小模型。
- **注意**:与我们**不是一个赛道**(零样本 vs full-shot),只借思路不当对照组。
- **可引用点**:无参原型重建 + 置信度融合 + 单一全局阈值。

---

## B. 三套代码结构与可复用清单(带文件:行)

### B1. SPR(`benchmark/Best Efficiency/SPR-main/`)
| 文件 | 价值 | 给我们用 |
|---|---|---|
| `utils/speed_metrics.py` | ★★★ **效率测量** | `evaluate_model_performance`:参数量、`thop.profile` GFLOPs、`cuda.Event` 计时(**50 预热 / 200 次 / 去头 10%**)、bs[1,8]、FPS/吞吐、OOM 处理 → 直接改成我们的 `measure_efficiency.py` |
| `utils/metrics.py` | ★★★ **全套指标** | `cal_pro_score(expect_fpr=0.05/0.3)` AU-PRO;`compute_metrics` 出 8 指标(图/像素 AUROC·F1·AP + PRO0.3 + **PRO0.05**)+ tabulate 表 |
| `utils/metrics_pure.py` | ★ 轻量指标 | 无 PRO 的快速版 |
| `test.py` | ★★ 推理+提交管线 | results 字典结构 `{gt_sp,pr_sp,imgs_masks,anomaly_maps}`;写 float16 tiff + 二值 png(阈值 0.88 + 形态学开闭);高斯滤波 sigma=4;`setup_seed`(cudnn deterministic + CUBLAS_WORKSPACE_CONFIG) |
| `dataset.py` | ★ 数据 | meta.json 驱动;8 类清单;private 缺 GT 时返回全黑掩码兜底 |
| `pack_submission.py` | ★ 打包 | tar.gz |
| `utils/loss.py`, `scoring.py`, `anomaly_detection.py` | ○ | VisualAD 专用打分,参考 |
| `VisualAD_lib/*`, `utils/pe_wrapper.py`, `spatial_cross_attention.py` | ✗ 跳过 | PE 基础模型 + SCA 适配器 |

### B2. SuperADD(`benchmark/SuperADD/SuperADD-main/`)
| 文件 | 价值 | 给我们用 |
|---|---|---|
| `utils/industrial/evaluate.py` | ★★★ **官方式 SegF1** | `compute_seg_f1`:每张坏图 PR 曲线取 max F1(oracle 版);只评坏图 |
| `utils/industrial/submission.py` | ★★★ **提交校验/打包** | 各类 private 张数、命名 `###_(regular\|mixed)`、float16 tiff、二值 png{0,255}、tar.gz |
| `tracks/.../post_process.py` | ★★ **形态学** | `multi_oriented_closing`(多向线核)、`fill_closed_regions`、`erosion_on_binary_maps` |
| `tracks/.../model.py` | ★★ 管线参考 | `PreProcessing`(亮度增强+resize+norm)、`PatchedExecution`(无缝 overlap 分块)、`SuperADD.train/predict`(记忆库+阈值)、`to_disk/from_disk` |
| `tracks/.../nearest_neighbor.py` | ★ kNN/子采样 | `nearest_neighbors`(cdist+topk)、`subsampling_distance_based_fast`(coreset) |
| `utils/industrial/dataset.py` | ★ **印证我的加载器** | `MVTecAD2Dataset` 结构与我写的一致 |
| `utils/industrial/types.py` | ★ | Category/Split StrEnum + dataclass |
| `utils/auto_batch.py` | ★ | `auto_batch_size` 自动探测显存最大 batch(8G 卡有用) |
| `utils/industrial/paths.py`, `train/test/submit.py` | ○ | 路径助手 + 薄 main 包装 |

### B3. ISVL++(`benchmark/ISVL++/isvl-plusplus-main/`)
| 文件 | 价值 | 给我们用 |
|---|---|---|
| `mvtec2_dataset.py` | ★★★ **光照增强** | `RandomLightingSimulation`:曝光+gamma、方向梯度、阴影斑、高光斑、暗角、噪声(张量级,Normalize 前) → **我们光照蒸馏的核心** |
| `utils.py` / `utils2.py` | ★★★ **师生工具+指标** | `cal_anomaly_maps(fs_list,ft_list)`(**师生多层特征距离异常图 = STFPM 核心**)、`global_cosine_hm_adaptive`/`soft_mining_loss`(余弦+难例挖掘损失)、`ader_evaluator`/`compute_pro`(指标)、`f1_score_max`/`return_best_thr`、`WarmCosineScheduler`、`synthesize_dtd_perlin`+`DTDTextureBank`+`make_perlin_mask`(DTD+Perlin 异常合成) |
| `split_crop.py` | ★★ 滑窗裁剪 | 窗口 1024、重叠 0.2、边界对齐、复制填充 |
| `isvl_train_and_test++.py` | ★★ 主管线 | 裁剪坐标解析、**merge record**(重叠区平均把 crop 拼回原图)、running stats(μ/σ 直方图)、`save_merged_anomaly_maps`(tiff) |
| `isvl_select_threshold.py` | ★★ 阈值+光照 | μ+kσ 阈值搜索;`apply_random_global/local_illumination`、`build_illumination_augmented_dataset` |
| `threshold_map.py` | ★ 二值化 | 按类+split 的 JSON 阈值 → cv2 二值化存 png |
| `convert_tiff_to_float16.py`, `check_and_prepare_data_for_upload.py`, `submit_utils.py` | ★★ 提交 | float16 转换 + 提交校验 + 打包 |
| `optimizers/StableAdamW.py` | ★ 优化器 | StableAdamW |
| `SAMHQ-Finer.py` | ○ 后处理工具 | `fill_holes`、`get_topn_bounding_boxes`、`apply_coarse_constraint`(SAM 部分跳过) |
| `models/*`, `dinov*/`, `sam3-260512/`, `segment_anything_hq/`, `beit/` | ✗ 跳过 | 基础模型骨干 |

---

## C. 直接拿来给"轻量师生"用的(最可操作清单)

1. **评测指标** → 移植 SPR `utils/metrics.py`(图/像素 AUROC·F1·AP + AU-PRO@0.05/0.3)+ SuperADD `evaluate.py`(官方式 SegF1)。两版交叉校验。**额外按光照条件分别报告**(我们的卖点)。
2. **师生异常图 + 损失** → ISVL `utils.py::cal_anomaly_maps`(逐层 `1−cos(fs,ft)`→上采样→多层**求均值**;MSE 可选,源码里注释着)+ `global_cosine_hm_adaptive`/`soft_mining_loss`(cosine、或 cosine+0.2·MSE,均带难例挖掘梯度重加权)。MSE/cosine 两种损失正好对上 rubric。**已读函数体校验属实。**
3. **光照增强蒸馏** → 移植 ISVL `RandomLightingSimulation`;teacher 看干净图、student 在该增强下匹配 teacher 特征。
4. **效率测量** → SPR `speed_metrics.py` 的方法学(预热+cuda.Event+去头+bs[1,8]→参数/GFLOPs/延迟/FPS/吞吐)。
5. **高分辨率处理** → ISVL `split_crop.py` 滑窗 / SuperADD `PatchedExecution` 无缝分块;或简单降采样到 256/512(小缺陷类用 512)。
6. **阈值(只用训练集)** → SuperADD 95 分位×增益,或 ISVL μ+kσ。
7. **后处理** → SuperADD `post_process.py` 多向闭合+填洞。
8. **在线榜提交** → SuperADD `submission.py` 校验/打包 + ISVL `convert_tiff_to_float16.py`;Runtime/Memory 自填我们实测值。
9. **复现性** → SPR `setup_seed`(cudnn deterministic + CUBLAS_WORKSPACE_CONFIG);SuperADD `auto_batch_size`(8G 卡自动 batch);ISVL `WarmCosineScheduler`。

---

## D. 官方指标 & 提交协议(权威参照)

- **SegF1(官方榜)**:**单一全局阈值**出二值图、对全部像素(**含好图**,误报扣精度)算一次 `f1_score`,priv/mixed 分别排名。证据:SuperADD `test.py` 把所有图 ravel 后 `f1_score(gt, binary_maps)`。本地 `evaluate.py` 则是 **oracle 版**(每张坏图 PR 曲线 max F1、只评坏图)——**两者不同,我们两版都实现**(oracle 调试用,单阈值版对齐论文/榜)。
- **AucPro_0.05**:**基于连通域的 PRO**(逐区域重叠率 vs FPR,积分到 FPR=0.05 再归一),用 SPR `metrics.py::cal_pro_score(expect_fpr=0.05)`。⚠️ 注意 SuperADD `test.py` 里的 `roc_auc_score(max_fpr=0.05)` 只是**像素 ROC 代理**,**不等于**官方 region-based AucPro —— 实现时以 `cal_pro_score` 为准。**ClassF1**:阈值化后图像级 F1。
- **提交**:`.tar.gz`,`anomaly_images/<类>/test_private/###_regular.tiff` + `test_private_mixed/###_mixed.tiff`(**float16 单通道 2D**);可选 `anomaly_images_thresholded/.../###.png`(值{0,255})。索引 0..N-1 全齐。private 张数:can321/fabric314/fruit_jelly255/rice277/sheet_metal142/vial276/wallplugs232/walnuts228。**按模型输出尺寸提交**(服务器双线性上采样)。**每 7 天 2 次**。**Runtime/Memory 自填**。

---

## E. 对比 baseline(SegF1 % 均值,priv / mixed)—— 做权衡图用

| 方法 | priv / mixed | 类型 | 光照掉点 |
|---|---|---|---|
| PatchCore | 3.7 / 3.4 | 记忆库(小特征) | 小但本来就差 |
| **EfficientAD** | **15.4 / 8.0** | **轻量师生** | **腰斩(我们的靶子)** |
| MSFlow | 21.8 / 9.0 | 流模型 | 崩(-12.8) |
| SimpleNet | 17.7 / 8.7 | 轻量 | 崩 |
| DSR | 10.9 / 9.5 | 重建 | 稳但低 |
| RD / RD++ | 18.1 / 16.7,19.2 / 16.7 | 重建蒸馏 | **稳(-1.5)但重** |
| ISVL | 53.81 / 51.43 | 重基础模型 | 稳 |
| RoBiS | 51.0 / 46.52 | 重 | 稳 |
| ISVL++ | 58.31 / 53.75 | 重 | 稳 |
| SuperADD | 57.42 / 54.35 | 重 training-free | 稳 |

**空角 = 又小(EfficientAD 级参数/延迟)又稳(RD 级光照掉点)**。逐类别:Can≈0-21(几乎不可能)、Wallplugs 难、Fabric≈88 最易 → 演示先用 Fabric/Rice/SheetMetal/Walnuts,8 类全报。

---

## F. 可借鉴超参速查

- **ISVL++**:StableAdamW lr 5e-4/3e-4,batch 8,12 epoch,grad-clip 0.1,warmup-cosine,crop 1024→512,seg 融合 0.03,k=5。
- **SuperADD**:DINOv3 层 7/15/23/31,patch 640/overlap 128,resize 0.625,亮度[0.8,1.2],阈值 95 分位×1.3-1.5,闭合 16×半径26,kNN k=1。
- **SPR**:PE 层 6/12/18,5 epoch,batch 8,AdamW lr 1e-3 cosine,seed 42,INP 12 原型/5 迭代,动态 alpha 0.1+0.1·conf∈[0.1,0.8],高斯 sigma 4,二值阈 0.88。
