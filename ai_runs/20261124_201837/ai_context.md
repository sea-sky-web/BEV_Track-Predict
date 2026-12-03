# AI Iteration Context

## 1. Iteration ID

20261124_201837

## 2. Previous Iteration

`ai_runs/20261124_144550/`（历史 Actions 产物永久归档）

## 3. Previous Metrics Summary

上一条可比较的 ResNet-18 + concat 结果来自 Run 101/102，仅完成 5/10 epoch：Precision 0.9681763、Recall 0.8308824、F1 0.8942906、MODA 0.8035714、MODP 0.7355956、定位误差 0.1322022 m、TP/FP/FN 791/26/161。

此前 MobileNet-V2 + geo_confidence_v1 的 Run 103/104 完成 9/10 epoch：Precision 0.9093686、Recall 0.9380252、F1 0.9234747、MODA 0.8445378、MODP 0.7495203、定位误差 0.1252398 m、TP/FP/FN 893/89/59。

## 4. Observed Problem

训练 workflow 缺少 seed 透传，`colab exec` 的 7200 秒预算不足以完成 10 epoch，且训练步骤的 `continue-on-error: true` 会把超时伪装成 workflow success。失败路径还可能因 `bash -e` 在 `wait` 非零时提前退出，跳过最终下载。

## 5. Improvement Hypothesis

Because 既有 ResNet 基线被 2 小时 exec 超时截断且失败状态被吞掉，we change 仅训练 workflow 的 seed、分层超时、退出码传播和收尾下载，expect ResNet-18 + concat 能完整跑完 10 epoch，训练失败时 workflow 也能保持真实失败结论并保全日志与可用产物。

## 6. Changes Made

- `.github/workflows/colab-train.yml`：新增并透传 `seed`；exec 超时调整为 14400 秒，step 超时调整为 300 分钟；移除 `continue-on-error`；显式保存并恢复训练退出码；最终下载区分必需与可选产物；artifact 增加 `train_exec.log`。
- 修复提交：`d6f6cc8ddbecbd4344885c1b64cd4f1a3a54d415`。
- GitHub Actions Run 105 完整训练、评估、可视化、artifact 上传和 Colab session 关闭，全部步骤成功。
- 直接可用 checkpoint、评估 JSON、训练日志、workflow 日志和可视化归档至 GitHub Release `v0.3.0-audit-checkpoints`，并记录 SHA256。

## 7. Training Configuration

- Dataset/views: WildTrack, 0–6
- Backbone/fusion: ResNet-18 + concat
- Seed: 42
- Epochs: 10/10
- Batch size: 1
- Optimizer/scheduler: SGD + OneCycleLR
- Learning rate / weight decay: 0.1 / 0.0005
- Pretrained / augmentation: true / false
- Loss: MSE, offset weight 0
- Frames: train 0–319, validation 320–359, test 360–399
- Runtime: NVIDIA T4; workflow duration about 3 h 53 min

## 8. Evaluation Configuration

验证集网格搜索在 frames 320–359 选择 threshold 0.35、NMS radius 7.0；测试集 frames 360–399 固定使用该组超参。检测指标使用世界坐标 GT、greedy matching 和 0.5 m MODA 匹配距离。

## 9. Current Metrics

| Metric | Run 105 |
|---|---:|
| Precision | 0.9567627 |
| Recall | 0.9065126 |
| F1 | 0.9309601 |
| MODA | 0.8655462 |
| MODP | 0.7671950 |
| Localization error | 0.1164025 m |
| TP / FP / FN | 863 / 39 / 89 |
| Test loss / BEV loss / image loss | 0.0033055 / 0.0023722 / 0.0009334 |
| Params / model size | 32,721,668 / 125.235 MB |

## 10. Result Interpretation

相对同配置的 5-epoch ResNet 结果，完整 10 epoch 的 MODA 提高 6.20 个百分点，MODP 提高 3.16 个百分点，Recall 提高 7.56 个百分点，F1 提高 3.67 个百分点；Precision 降低 1.14 个百分点，定位误差降低约 1.58 cm。TP 增加 72、FN 减少 72、FP 增加 13。该对比主要支持“完成训练预算改善召回与总体检测质量”，但 checkpoint 是末 epoch 而非验证最佳 epoch，且仍只有 seed 42。

相对 9-epoch MobileNet-V2 + geo_confidence_v1，Run 105 的 MODA 高 2.10 个百分点、MODP 高 1.77 个百分点、F1 高 0.75 个百分点、Precision 高 4.74 个百分点，但 Recall 低 3.15 个百分点。由于 backbone、fusion、BEV head 和训练 epoch 均不一致，这不是有效消融，不能据此证明 ResNet/concat 优于 proposed model；它只说明此前“轻量模型 MODA +4.1pp”的方向在当前不等预算单种子快照中已反转。

## 11. Next Iteration Recommendation

下一次 GPU 运行应采用完全相同协议，补跑 MobileNet-V2 + geo_confidence_v1、seed 42、10 epoch，并与 Run 105 做同预算配对比较。完成这组配对后，再决定是否扩展为两个模型各 3 个种子的统计实验。该运行需用户另行明确授权后触发。

## 12. Do Not Do Next

- 不要把本次单种子结果写成显著性结论或最终论文主表。
- 不要把 Run 105 与 9-epoch MobileNet 差异归因于 fusion 单一因素。
- 不要在同预算配对结果出来前启动 Module 2、tracking、ReID 或新的大框架。
- 不要把 checkpoint、数据集或 Release 附件提交进 Git。
- 不要未经用户审阅与明确授权连续触发多次 T4 训练。
