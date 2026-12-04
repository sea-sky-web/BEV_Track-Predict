# AI Iteration Context

## 1. Iteration ID

20261203_185902（按 Actions 创建时间，Asia/Shanghai）

[Run 108](https://github.com/sea-sky-web/BEV_Track-Predict/actions/runs/47091446438) 于 2026-12-03 18:59:02 创建，约 2 小时 16 分后完成。运行分支为 `docs/paper-readiness-audit`，来源提交为 `0fedb15f2eb725c2c77ba9867a885cde94ee6cf3`（[PR #96](https://github.com/sea-sky-web/BEV_Track-Predict/pull/96)）。

## 2. Previous Iteration

[Run 106](../20261203_134710/ai_context.md)，MobileNet-V2 + `geo_confidence_v1` + legacy `BEVHeadDilated`，seed 42，10/10 epoch。

## 3. Previous Metrics Summary

- Precision: 0.9379524
- Recall: 0.9527311
- F1: 0.9452840
- MODA: 0.8897059
- MODP: 0.7738597
- Localization error: 0.1130701 m
- False positives: 60
- Missed detections: 45
- Main failure: 正式评估成功，可视化因 checkpoint 加载时的模型拓扑错配而失败。

## 4. Observed Problem

Run 105 与 Run 106 的 backbone、fusion 和 BEV head 同时不同。同为 10 epoch 仍无法从这组对比判断融合方案的影响。现有记录还缺少 MobileNet-V2 + `concat` + `dilated` 的完整训练结果。

## 5. Improvement Hypothesis

Because 既有基线同时改变了 backbone 和 BEV head，we change 使用 `concat` 替换 `geo_confidence_v1`，固定 MobileNet-V2、`dilated` head 和训练预算，expecting `geo_confidence_v1` 的 MODA、F1 高于拼接对照，因为逐位置的置信度加权能下调不可靠视角的贡献。

## 6. Changes Made

本轮执行与归档使用已合入的 [PR #95](https://github.com/sea-sky-web/BEV_Track-Predict/pull/95) 和 [PR #96](https://github.com/sea-sky-web/BEV_Track-Predict/pull/96)。与实验直接相关的变更如下。

- 模型接口：`src/models.py` 将 head 选择与 fusion 解耦。Run 108 显式请求 `dilated`；Run 106 的旧规则使用同一类型 `BEVHeadDilated`。
- 训练与评估配置：`src/train_main.py`、`src/evaluate_main.py`、`scripts/colab_train.py` 和训练 workflow 透传 head 设置，评估输出记录实际拓扑。
- 可视化修复：`scripts/colab_train.py` 将 backbone、fusion、head 传给 `scripts/visualize_prediction.py`，图像使用本轮 checkpoint 生成。
- 实验记录：新增本时间戳目录，更新 `ai_runs/latest_run.txt` 和当前行动入口。

## 7. Training Configuration

- dataset: WildTrack
- views: 0,1,2,3,4,5,6
- epochs: 10/10
- batch_size: 1
- learning_rate: 0.1（命令 `lr_init` 与 OneCycleLR `max_lr`）
- max_frames: 320（训练帧 0–319；逐 epoch 验证帧 320–359）
- device: NVIDIA Tesla T4
- seed: 42
- checkpoint_path: `outputs/train_multicam_mvdet_style_v3/model_final.pth`，第 10 轮结束后保存，日志索引为 9
- pretrained: true（ImageNet MobileNet-V2）
- backbone: mobilenet_v2
- fusion_mode: concat
- bev_head_mode: dilated（请求值和解析值均为 `dilated`）
- augment: false
- augment_hflip_prob: 0.0（增强关闭，未应用）
- augment_color_jitter: disabled
- optimizer: SGD，momentum 0.5
- scheduler: OneCycleLR
- weight_decay: 0.0005
- freeze_backbone_epochs: 0
- loss: MSE，`alpha=1.0`，`bev_pos_weight=1.0`，`offset_weight=0.0`

## 8. Evaluation Configuration

- model_path: `model_final.pth`
- views: 0,1,2,3,4,5,6
- threshold: 0.300
- distance_threshold: 标注的世界坐标，贪心匹配 0.5 m。原始 JSON 中的 `det_dist_thr=3.0` 是 BEV 网格回退路径的配置值。
- moda_distance_threshold_m: 0.5
- min_distance: NMS 半径 7.0 个下采样网格
- nms_ksize: 3
- max_preds: 0（不设预测数量上限）
- metrics_output: `outputs/eval_results.json`
- device: NVIDIA Tesla T4
- max_frames: 40（测试帧 360–399）

在验证帧 320–359 上扫描 22 个分数阈值和 6 个 NMS 半径，选出 `0.300 / 7.0` 后固定用于测试。验证集 MODA 为 0.9298780，F1 为 0.9642302。原始 JSON 中 `extraction_config.det_min_distance=6.0` 是默认参数值；有效半径以实际命令中的 `--det_min_distances=7.0` 和 `det_best_nms_radius=7.0` 为准。实际命令与关键输出见 [日志摘录](train_tail.log)。

## 9. Current Metrics

| 测试指标 | Run 108 `concat` | Run 106 `geo_confidence_v1` | 差值（108 − 106） |
|---|---:|---:|---:|
| Precision | 0.9264249 | 0.9379524 | −1.15 pp |
| Recall | 0.9390756 | 0.9527311 | −1.37 pp |
| F1 | 0.9327074 | 0.9452840 | −1.26 pp |
| MODA | 0.8644958 | 0.8897059 | −2.52 pp |
| MODP | 0.7472354 | 0.7738597 | −2.66 pp |
| Localization error | 0.1263823 m | 0.1130701 m | +1.33 cm |
| TP / FP / FN | 894 / 71 / 58 | 907 / 60 / 45 | −13 / +11 / +13 |
| 参数量 | 12,692,485 | 5,684,241 | +7,008,244 |
| 验证集选出的阈值 / NMS | 0.300 / 7.0 | 0.325 / 6.0 | — |

两轮测试均使用 952 个真实行人标注。完整精度数值、损失和校验值见 [metrics.json](metrics.json)。从 [Actions 产物](https://github.com/sea-sky-web/BEV_Track-Predict/actions/runs/47091446438/artifacts/15723303235) 已下载并读回 `model_final.pth`、`eval_results.json`、`train_exec.log` 和第 0 帧的两张可视化图。产物保留期限截至 2027-03-03 18:59:06（Asia/Shanghai）。

## 10. Result Interpretation

No。把 fusion 从 `geo_confidence_v1` 换成 `concat` 后，本次单种子结果的 MODA 下降 2.52 个百分点，F1 下降 1.26 个百分点，误检多 11 个，漏检多 13 个。两轮使用同一 backbone、head 家族和训练预算。拼接将送入 head 的通道数从 514 增至 3586（均含 2 个坐标通道），整个模型参数量增至 2.23 倍。

固定后处理的直接比较按协议记为 Inconclusive。两轮用同一验证集选参流程，各自选择分数阈值与 NMS 半径，因此上述差值对应两个完整的融合方案在各自验证集选定工作点上的表现。几何先验自身的贡献仍待 `confidence_v2` 对照，跨种子稳定性仍待复验。

训练在 T4 完成 10 个 epoch。验证、测试均正常退出，`mobilenet_v2 + concat + dilated` 的 checkpoint 成功加载并生成预测图和叠加图。此处的可视化验证对应 Run 108 的实际拓扑。

## 11. Next Iteration Recommendation

- Next action: 经单独授权后，用相同预算运行 MobileNet-V2 + `confidence_v2` + `dilated`，与 Run 106 的 `geo_confidence_v1` 配对。
- Reason: 该对照能进一步衡量几何先验相对普通置信度加权的贡献。
- Expected validation: 以相同的 seed、数据划分、末轮 checkpoint 规则、验证选参网格和 0.5 m 匹配记录 MODA、F1、MODP、定位误差、FP 和 FN。

## 12. Do Not Do Next

- 不用 seed 42 的单次结果宣称统计显著性或把 Run 106 与 Run 108 的差值归因于几何先验本身。
- 不用测试集重新选择分数阈值或 NMS 半径。
- 不提交 checkpoint、数据集或 Actions 产物压缩包到 Git。
- 不扩展到 tracking、ReID、轨迹预测或占用流。
