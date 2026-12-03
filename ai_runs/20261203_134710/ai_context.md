# AI Iteration Context

## 1. Iteration ID

20261203_134710

## 2. Previous Iteration

`ai_runs/20261124_201837/`（ResNet-18 + concat、seed 42、10 epoch 同协议基线）

## 3. Previous Metrics Summary

- Precision: 0.9567627
- Recall: 0.9065126
- F1: 0.9309601
- MODA: 0.8655462
- MODP: 0.7671950
- Localization error: 0.1164025 m
- False positives: 39
- Missed detections: 89
Main failure: MobileNet-V2 + geo_confidence_v1 此前只完成 9/10 epoch，不能与该 10-epoch 基线做同预算比较。

## 4. Observed Problem

当前修正协议下缺少 MobileNet-V2 + geo_confidence_v1、seed 42、10 epoch 的完整结果，已有 Run 103/104 仅完成 9/10 epoch。

## 5. Improvement Hypothesis

Because 既有 MobileNet-V2 结果少一个完整 epoch，we change 仅补齐相同 seed、训练帧数和 10-epoch 预算，expect 得到可与 Run 105 做同预算整体方案比较的正式结果；本轮不把差异归因于 fusion 单一因素。

## 6. Changes Made

Changed files:
- No model, training, evaluation, or configuration code changed.
- Triggered GitHub Actions Run 106 on commit `e9eb189af321b6099b3338cba92c47cc530827a4`.
- Added this timestamped experiment record after artifact readback.

Change type: training/evaluation and experiment logging only.

## 7. Training Configuration

- dataset: WildTrack
- views: 0,1,2,3,4,5,6
- epochs: 10/10
- batch_size: 1
- learning_rate: 0.1
- max_frames: 320
- device: NVIDIA Tesla T4
- seed: 42
- checkpoint_path: `model_final.pth` in artifact `bev-checkpoint-run106`
- pretrained: true
- backbone: mobilenet_v2
- fusion_mode: geo_confidence_v1
- augment: false
- augment_hflip_prob: 0.0
- augment_color_jitter: disabled
- optimizer: SGD
- scheduler: OneCycleLR
- weight_decay: 0.0005
- freeze_backbone_epochs: 0
loss: MSE, offset_weight=0.0

## 8. Evaluation Configuration

- model_path: `model_final.pth`
- views: 0,1,2,3,4,5,6
- threshold: 0.325, selected on validation frames 320-359
- distance_threshold: greedy world-coordinate matching at 0.5 m
- moda_distance_threshold_m: 0.5
- min_distance: 6.0 reduced-grid cells, selected on validation
- nms_ksize: 3
- max_preds: 0
- metrics_output: `eval_results.json`
- device: NVIDIA Tesla T4
max_frames: test frames 360-399, 40 frames

## 9. Current Metrics

| Metric | Run 106 |
|---|---:|
| Precision | 0.9379524 |
| Recall | 0.9527311 |
| F1 | 0.9452840 |
| MODA | 0.8897059 |
| MODP | 0.7738597 |
| Localization error | 0.1130701 m |
| TP / FP / FN | 907 / 60 / 45 |
| Test loss / BEV loss / image loss | 0.0030403 / 0.0020384 / 0.0010020 |
| Params / model size | 5,684,241 / 25.638 MB |

## 10. Result Interpretation

相对 Run 105 的 ResNet-18 + concat 同预算基线，MobileNet-V2 + geo_confidence_v1 的 MODA 提高 2.416 个百分点、MODP 提高 0.666 个百分点、Recall 提高 4.622 个百分点、F1 提高 1.432 个百分点，定位误差降低 0.00333 m；Precision 降低 1.881 个百分点。TP 增加 44、FN 减少 44、FP 增加 21。参数量从 32.72M 降至 5.68M，减少 82.63%（约 5.76 倍）。

该结果支持“完整训练预算下，轻量整体方案在本次 seed 42 运行中优于 ResNet-18 + concat 基线”，但仍是单 seed，并且 backbone、fusion 和 BEV head 同时变化，不能证明增益来自 geo-confidence fusion。

正式训练和数值评估成功。可视化步骤仍因 `visualize_prediction.py` 使用默认 ResNet-18 + concat 拓扑加载 MobileNet-V2 + geo_confidence_v1 checkpoint 而失败；该可选步骤不影响本轮数值指标，但应作为独立工具链缺陷修复。

## 11. Next Iteration Recommendation

先设计并评审一个最小的 fusion/head 解耦实验接口，使同一 MobileNet-V2 backbone 和同一 BEV head 下可比较 concat、confidence_v2 与 geo_confidence_v1。代码改动前先修复或显式传递可视化脚本的 backbone/fusion 参数，并补充对应测试。多 seed 统计实验在消融接口确定后再逐次申请运行授权。

## 12. Do Not Do Next

- 不要把本次单 seed 的 +2.416pp MODA 写成统计显著结论。
- 不要把整体方案增益归因于 fusion 单一因素。
- 不要直接修改 Module 2 或使用本次结果宣称跟踪/预测改进。
- 不要未经方案评审就重构模型或连续触发多次 GPU 训练。
- 不要提交 checkpoint、数据集或 artifact ZIP 到 Git。
