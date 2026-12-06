# AI Iteration Context

## 1. Iteration ID

20261206_162147（按 Actions 创建时间，Asia/Shanghai）

[Run 112](https://github.com/sea-sky-web/BEV_Track-Predict/actions/runs/47627485454) 于 2026-12-06 16:21:47（`2026-12-06T08:21:47Z`）创建，2026-12-06 18:34:29（`2026-12-06T10:34:29Z`，约 2 小时 12 分 42 秒）完成。运行分支为 `docs/paper-readiness-audit`，源提交为 `8b2de54ee6616992b240f7d709308b26ce5adbf3`。（注：同配置触发期间的前序运行 Run 109 `47357875936`、Run 110 `47475490401` 因远端环境中断失败，Run 111 `47502042071` 手动取消，本轮 Run 112 无代码变更完整跑通 10/10 epoch。）

## 2. Previous Iteration

[Run 108](../20261203_185902/ai_context.md)，MobileNet-V2 + `concat` + `dilated`，seed 42，10/10 epoch（以及配对参照 [Run 106](../20261203_134710/ai_context.md)，MobileNet-V2 + `geo_confidence_v1` + `dilated`，seed 42，10/10 epoch）。

## 3. Previous Metrics Summary

- Precision: 0.9264249（Run 108 `concat`）/ 0.9379524（Run 106 `geo_confidence_v1`）
- Recall: 0.9390756（Run 108）/ 0.9527311（Run 106）
- F1: 0.9327074（Run 108）/ 0.9452840（Run 106）
- MODA: 0.8644958（Run 108）/ 0.8897059（Run 106）
- MODP: 0.7472354（Run 108）/ 0.7738597（Run 106）
- Localization error: 0.1263823 m（Run 108）/ 0.1130701 m（Run 106）
- False positives: 71（Run 108）/ 60（Run 106）
- Missed detections: 58（Run 108）/ 45（Run 106）
- Main failure: 缺少 MobileNet-V2 + `confidence_v2` + `dilated` 的同预算对照，无法将 Run 106 相对 Run 108 的 +2.52 pp MODA 拆分为“内容注意力压缩加权”与“静态几何分支”的各自贡献。

## 4. Observed Problem

Run 108（`concat`）与 Run 106（`geo_confidence_v1`）同时相差两重因素：（1）1×1 联合通道压缩与内容注意力加权求和；（2）静态几何评分分支（`geo_score_net + beta`）。在缺少纯内容注意力融合 `confidence_v2` 同预算结果的条件下，无法隔离几何先验本身的净增量。

## 5. Improvement Hypothesis

Because Run 108 与 Run 106 之间混杂了内容注意力压缩融合与静态几何提示两项改动，we change 仅将 `fusion_mode` 设为 `confidence_v2`（固定 MobileNet-V2、`dilated` 检测头、seed 42 和 10-epoch 训练预算），expecting `confidence_v2` 相对 Run 108（`concat`）显著降低参数量并提升 MODA/F1，同时通过与 Run 106（`geo_confidence_v1`）配对量化静态几何分支的单种子边际效应，because `ConcatAttentionFusion` 与 `GeoConfidenceFusion` 严格同构且仅相差 `geo_score_net + beta` 通路。

## 6. Changes Made

Changed files:
- 模型、训练、评估与配置源码：无变更（直接运行提交 `8b2de54ee6616992b240f7d709308b26ce5adbf3`）。
- 实验记录归档：新增 `ai_runs/20261206_162147/`，更新 `ai_runs/latest_run.txt`、`ai_runs/latest/` 便利指针及 `docs/active_plan.md` 当前状态。

Change type: training/evaluation execution readback and documentation/logging update only.

## 7. Training Configuration

- dataset: WildTrack
- views: 0,1,2,3,4,5,6
- epochs: 10/10
- batch_size: 1
- learning_rate: 0.1（命令 `lr_init` 与 OneCycleLR `max_lr`）
- max_frames: 320（训练帧 0–319；逐 epoch 验证帧 320–359）
- device: NVIDIA Tesla T4
- seed: 42
- checkpoint_path: `outputs/train_multicam_mvdet_style_v3/model_final.pth`（第 10 轮 epoch 9 结束后保存）
- pretrained: true（ImageNet MobileNet-V2）
- backbone: mobilenet_v2
- fusion_mode: confidence_v2
- bev_head_mode: dilated（请求值与解析值均为 `dilated`）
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
- threshold: 0.300（验证帧 320–359 网格扫描选定）
- distance_threshold: 标注的世界坐标，贪心匹配 0.5 m（原始 JSON 中 `det_dist_thr=3.0` 为网格回退默认字段）
- moda_distance_threshold_m: 0.5
- min_distance: NMS 半径 7.0 个下采样网格（验证帧 320–359 选定；原始 JSON `extraction_config.det_min_distance=6.0` 为默认字段，实际命令 `--det_min_distances=7.0` 与 `det_best_nms_radius=7.0` 生效）
- nms_ksize: 3
- max_preds: 0
- metrics_output: `outputs/eval_results.json`
- device: NVIDIA Tesla T4
- max_frames: 40（测试帧 360–399，共 952 个真实行人标注）

验证集（帧 320–359）22 阈值 × 6 NMS 半径扫描最优为 `threshold=0.300, NMS=7.0`，验证集 MODA 为 `0.9420732`，验证集 F1 为 `0.9704510`。

## 9. Current Metrics

| 指标 | Run 108 `concat` | **Run 112 `confidence_v2`** | Run 106 `geo_confidence_v1` | 第一跳（112 − 108） | 第二跳（106 − 112） |
|---|---:|---:|---:|---:|---:|
| 验证选参 $(\tau / r_{\text{nms}})$ | 0.300 / 7.0 | **0.300 / 7.0** | 0.325 / 6.0 | 完全一致 | 工作点不同 |
| Validation MODA | 0.9298780 | **0.9420732** | 0.9390244 | +1.22 pp | −0.30 pp |
| Test Precision | 0.9264249 | **0.9395833** | 0.9379524 | +1.32 pp | −0.16 pp |
| Test Recall | 0.9390756 | **0.9474790** | 0.9527311 | +0.84 pp | +0.53 pp |
| Test F1 | 0.9327074 | **0.9435146** | 0.9452840 | +1.08 pp | +0.18 pp |
| **Test MODA** | 0.8644958 | **0.8865546** | 0.8897059 | **+2.21 pp** | **+0.32 pp** |
| Test MODP | 0.7472354 | **0.7643896** | 0.7738597 | +1.72 pp | +0.95 pp |
| Localization error | 0.1263823 m | **0.1178052 m** | 0.1130701 m | −0.86 cm | −0.47 cm |
| TP / FP / FN | 894 / 71 / 58 | **902 / 58 / 50** | 907 / 60 / 45 | +8 / −13 / −8 | +5 / +2 / −5 |
| 参数量 | 12,692,485 | **5,684,236** | 5,684,241 | −7,008,249 (−55.22%) | +5 |

从 [Actions 产物 `bev-checkpoint-run112`](https://github.com/sea-sky-web/BEV_Track-Predict/actions/runs/47627485454/artifacts/15982972885)（保留至 `2027-03-06T08:21:49Z`）已完整读回并校验 `model_final.pth`、`eval_results.json`、`train_exec.log`、`bev_prediction.png` 与 `bev_overlay.png`，SHA256 见 [metrics.json](metrics.json)。

## 10. Result Interpretation

- **相对 Run 108（`concat` → `confidence_v2`）：Yes（单种子固定后处理严格可比改进）。** 两轮不仅主干、检测头、随机种子与 10-epoch 预算完全相同，而且在验证集上独立选出了完全相同的后处理工作点（`threshold=0.300, NMS=7.0`），满足协议第 10 节的全部一致性要求。在此条件下，学习型内容注意力压缩融合将全模型参数量削减 **55.22%**（从 12.69M 降至 5.68M），同时将验证 MODA 提升 **+1.22 pp**、测试 MODA 提升 **+2.21 pp**（0.8645 → 0.8866）、测试 MODP 提升 **+1.72 pp**、F1 提升 **+1.08 pp**（误检减少 13、漏检减少 8）。该同工作点单种子对照支持内容注意力压缩融合本身即可在减少 55.22% 参数的同时提升 2.21 pp 测试 MODA；Run 106 与 Run 108 的总差值不再归因于几何先验，且鉴于第二跳使用了不同后处理工作点，不对单种子差值作百分比独立贡献分解。
- **相对 Run 106（`confidence_v2` → `geo_confidence_v1`）：Inconclusive（单种子中性消融发现）。** 加入静态几何分支（`geo_score_net + beta`）后，验证集 MODA 变化为 **−0.30 pp**（0.9421 → 0.9390），测试集 MODA 变化为 **+0.32 pp**（0.8866 → 0.8897，952 个标注仅净差 3 个错误实例），验证与测试方向相反且两轮工作点不同（`0.300/7.0` vs `0.325/6.0`）。单种子证据表明未观测到一致的净增益，排除了“+2.52 pp 归功于几何先验”的过度归因；但鉴于单种子随机波动，依据“只有几何增量在多种子下稳定为正，才能认定几何先验有效”的判定准则，几何先验是否存在微弱贡献或完全冗余仍需多种子复验，当前不应反向断言“已证明完全无贡献”。

## 11. Next Iteration Recommendation

- Next action: 经用户单独授权后，优先补跑 MobileNet-V2 + `confidence_v2` + `dilated`（Run 112）与 MobileNet-V2 + `geo_confidence_v1` + `dilated`（Run 106）在 `seed=1, 2` 下的同预算 10-epoch 配对复验，直接检验几何增量（`geo_confidence_v1 − confidence_v2`）的跨种子均值与符号一致性；ResNet-18 + `concat` 主基线的多种子统计列为后续次级步骤。
- Reason: 单种子（`seed=42`）下几何分支在验证集（−0.30 pp）与测试集（+0.32 pp）间差值符号相反，需优先通过同种子配对复验直接判定几何增量是否稳定为正，并估计轻量模型的跨种子方差（审计 B2）。
- Expected validation: 产出 `seed ∈ {42, 1, 2}` 下 `confidence_v2` 与 `geo_confidence_v1` 的逐种子配对差值，以及测试集 Precision、Recall、F1、MODA、MODP、定位误差的 `mean ± std` 汇总记录。

## 12. Do Not Do Next

- 不要把单种子下 `geo_confidence_v1` 与 `confidence_v2` 的 +0.32 pp 测试集差值包装成几何先验有效，也不要在未做多种子复验前绝对化断言几何先验已被证伪。
- 不要重复触发 `seed=42` 的同配置训练任务。
- 不要在测试集上重选阈值或 NMS 半径。
- 不要提交模型权重、数据集、Actions 压缩包或本地未跟踪手稿目录到 Git。
