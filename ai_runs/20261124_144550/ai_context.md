# AI Iteration Context

## 1. Iteration ID

20261124_144550

## 2. Previous Iteration

ai_runs/20260902_082709/（论文就绪度审计；不是训练迭代）

## 3. Previous Metrics Summary

上一条正式 `ai_runs` 记录是审计，没有新训练指标。本次归档核实的历史结果如下：

| 模型 | 来源 | 完成 epoch | Precision | Recall | F1 | MODA | MODP | Localization error | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 + concat | Run 101 训练 / Run 102 评估 | 5/10 | 0.9681763 | 0.8308824 | 0.8942906 | 0.8035714 | 0.7355956 | 0.1322022 m | 26 | 161 |
| MobileNet-V2 + geo_confidence_v1 | Run 103 训练 / Run 104 评估 | 9/10 | 0.9093686 | 0.9380252 | 0.9234747 | 0.8445378 | 0.7495203 | 0.1252398 m | 89 | 59 |

Main failure: 两次训练均被 `colab exec --timeout 7200` 中断，但 GitHub workflow 因 `continue-on-error` 显示为 success；两个模型的训练预算不一致。

## 4. Observed Problem

Run 101–104 的 GitHub Actions artifact 将在 2026-12-02 至 2026-12-03 到期。此前 Release 只保存了两个 checkpoint、两份评估 JSON 和校验值，没有保存四个原始 artifact ZIP 与 workflow 日志，因此真实 epoch 数、超时堆栈和可视化失败证据仍可能丢失。

## 5. Improvement Hypothesis

Because 原始 Actions 产物和日志存在到期风险，we change 实验归档状态而不改变模型或指标，expect 后续复核与论文证据链更可靠 because Release 附件不依赖 Actions artifact 的短期保留期限，并提供服务端 SHA256 回读。

## 6. Changes Made

Changed files:
- `ai_runs/20261124_144550/ai_context.md`: 建立本次归档记录。
- `ai_runs/20261124_144550/metrics.json`: 保存来源运行、指标、附件和 SHA256。
- `ai_runs/20261124_144550/train_tail.log`: 保存历史训练完成 epoch 与超时摘要。
- `ai_runs/20261124_144550/error.log`: 区分本次归档状态和历史运行错误。
- `ai_runs/latest_run.txt`: 指向本记录。
- `docs/active_plan.md`: 将主要下一步从产物保全更新为训练工作流前置修复。

External archive:
- GitHub Release: https://github.com/sea-sky-web/BEV_Track-Predict/releases/tag/v0.3.0-audit-checkpoints
- 新增 4 个原始 Actions artifact ZIP、4 个 workflow log ZIP、1 个 manifest、1 个 SHA256 清单。
- Release 回读共 15 个附件；10 个新增附件均为 `uploaded`，服务端大小和 digest 与本地一致。
- 本地中转目录 `outputs/run_archive/` 在回读验证后删除；原有 `outputs/checkpoints/` 保留。

Change type: experiment archival and documentation only. No model, training, evaluation, or metric definition change.

## 7. Training Configuration

Training not performed in this iteration.

Historical source runs used WildTrack, seven views, seed 42, batch 1, SGD + OneCycleLR, learning rate 0.1, weight decay 0.0005, no augmentation, MSE loss, and `max_frames=320`. Run 101 used ResNet-18 + concat; Run 103 used MobileNet-V2 + geo_confidence_v1.

## 8. Evaluation Configuration

Evaluation not performed in this iteration.

Historical eval-only Runs 102 and 104 used train 0–319, validation 320–359 for hyperparameter selection, test 360–399 with fixed threshold 0.225 and NMS radius 8.0, world-coordinate ground truth, greedy matching, and 0.5 m MODA matching distance.

## 9. Current Metrics

No new model metrics were produced. The values in Section 3 are archived historical readbacks, not results of this iteration.

## 10. Result Interpretation

Artifact preservation succeeded, but model comparison remains inconclusive. The MobileNet-V2 result is 4.10 percentage points higher in MODA than the ResNet-18 result, while backbone, fusion, BEV head, and completed training epochs all differ. Both results are single-seed references and cannot establish statistical significance or isolate the fusion contribution.

Run 104 numerical evaluation succeeded. Its visualization step failed because `visualize_prediction.py` instantiated a ResNet-18 + concat topology for a MobileNet-V2 + geo_confidence_v1 checkpoint; this does not invalidate the saved numerical evaluation but remains a separate visualization defect.

## 11. Next Iteration Recommendation

Next action: minimally repair `.github/workflows/colab-train.yml` so workflow dispatch accepts and forwards `seed`, training has sufficient timeout, and a Colab timeout propagates as workflow failure. Validate the workflow change before authorizing any new GPU run.

## 12. Do Not Do Next

- Do not start the six-run, three-seed experiment before fixing seed forwarding and failure propagation.
- Do not claim that the 4.10-point MODA difference comes from fusion alone.
- Do not use the old-protocol MODA 0.8950 as a paper result.
- Do not start Module 2, tracking, ReID, trajectory prediction, or a new large BEV framework.
- Do not commit checkpoints, dataset files, or Release ZIP files into Git.
