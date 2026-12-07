# BEV_Track-Predict

基于 WildTrack 的 MVDet 风格多视角行人检测模型。输入 7 路同步摄像头图像和相机标定，输出鸟瞰视角（BEV）的行人占用热图和地面检测点。仓库提供从数据加载、训练到正式评估和预测可视化的完整检测流程。本文档覆盖行人检测模块。

```text
WildTrack 多视角图像
  → 共享图像编码器
  → 基于相机标定的 BEV 投影
  → 多视角特征融合
  → BEV 检测头
  → 行人热图与地面检测点
```

## 模型与实验结果

主实验使用 ImageNet 预训练的 MobileNet-V2 和 `dilated` BEV 检测头。训练、评估和可视化支持显式指定 `--backbone`、`--fusion_mode` 和 `--bev_head_mode`。同一 checkpoint 应使用与训练一致的配置。源码默认基线为 `resnet18 + concat + auto`，复现实验请使用下文的显式参数。

| 参数 | 实验配置与作用 |
| --- | --- |
| `--backbone mobilenet_v2` | 使用轻量共享图像编码器 |
| `--fusion_mode concat` | 拼接投影后的多视角特征 |
| `--fusion_mode confidence_v2` | 根据联合视角特征学习各位置的视角权重 |
| `--fusion_mode geo_confidence_v1` | 在内容置信度融合之外加入几何评分 |
| `--bev_head_mode dilated` | 固定使用空洞卷积检测头，供受控消融使用 |

`--bev_head_mode auto` 保留历史拓扑：`concat` 使用 `mvdet`，置信度融合使用 `dilated`。相机标定驱动的 BEV 投影用于所有融合模式，`geo_confidence_v1` 的额外几何评分是单独的消融项。

下表均为 WildTrack 七视角、MobileNet-V2、`dilated`、10 epoch 的正式测试结果。阈值和 NMS 由验证集选择。

| Fusion | Seed | 测试 MODA | 测试 F1 | 阈值 / NMS | 运行 |
| --- | ---: | ---: | ---: | --- | --- |
| `concat` | 42 | 86.45% | 93.27% | 0.300 / 7.0 | [108](https://github.com/sea-sky-web/BEV_Track-Predict/actions/runs/47091446438) |
| `confidence_v2` | 42 | 88.66% | 94.35% | 0.300 / 7.0 | [112](https://github.com/sea-sky-web/BEV_Track-Predict/actions/runs/47627485454) |
| `geo_confidence_v1` | 42 | 88.97% | 94.53% | 0.325 / 6.0 | [106](https://github.com/sea-sky-web/BEV_Track-Predict/actions/runs/47028777487) |
| `confidence_v2` | 1 | 88.24% | 94.26% | 0.300 / 6.0 | [113](https://github.com/sea-sky-web/BEV_Track-Predict/actions/runs/47647186892) |
| `geo_confidence_v1` | 1 | 88.34% | 94.23% | 0.300 / 7.0 | [114](https://github.com/sea-sky-web/BEV_Track-Predict/actions/runs/47753024053) |

在 seed 42 的相同后处理设置下，`confidence_v2` 相对 `concat` 的测试 MODA 提升 **2.21 个百分点**，F1 提升 **1.08 个百分点**，全模型参数从约 12.69M 降至 5.68M（减少 **55.22%**）。额外几何先验在两个种子下均带来小幅 MODA 上升，F1 变化方向不一致，且比较使用各模型的验证集工作点。几何先验的独立增益仍未确定。完整对照见 [Run 112 实验分析](https://github.com/sea-sky-web/BEV_Track-Predict/blob/1f525ca1328a5428a123680fae613dc20a8163ad/ai_runs/20261206_162147/ai_context.md#9-current-metrics)。

## 安装和数据

在仓库根目录安装依赖，并为当前设备准备相互匹配的 PyTorch 与 torchvision。

```bash
python -m pip install -r requirements.txt
```

将 WildTrack 解压到 `wildtrack/`，或通过 `--data_root` 指定实际路径。图像文件名应与对应帧标注的文件名匹配，完整结构见 [数据契约](docs/dataset_contract.md)。

```text
wildtrack/
├── annotations_positions/   # 每帧行人标注
├── calibrations/             # intrinsic_zero/ 与 extrinsic/
├── Image_subsets/             # C1/ 至 C7/
└── rectangles.pom
```

## 训练、评估与可视化

以下命令以 Run 112 的轻量配置为例。训练使用帧 0–319；验证用帧 320–359；测试用帧 360–399。以下帧号均为排序后的数据索引。

```bash
python src/train_main.py \
  --data_root wildtrack --views 0,1,2,3,4,5,6 --device cuda \
  --max_frames 320 --epochs 10 --batch 1 --seed 42 \
  --backbone mobilenet_v2 --pretrained true \
  --fusion_mode confidence_v2 --bev_head_mode dilated --augment false \
  --optimizer sgd --scheduler onecycle --lr_init 0.1 --weight_decay 0.0005 \
  --freeze_backbone_epochs 0 --alpha 1.0 --loss_type mse \
  --bev_pos_weight 1.0 --offset_weight 0.0
```

训练将每轮权重写入 `outputs/train_multicam_mvdet_style_v3/model_final.pth`。正式实验采用末轮权重，先在验证集搜索工作点。下例使用 Run 112 的搜索网格。

```bash
python src/evaluate_main.py \
  --data_root wildtrack --views 0,1,2,3,4,5,6 --device cuda \
  --model_path outputs/train_multicam_mvdet_style_v3/model_final.pth \
  --backbone mobilenet_v2 --fusion_mode confidence_v2 --bev_head_mode dilated \
  --frame_start 320 --max_frames 40 --report_detection --loss_type mse \
  --det_thresholds=-0.50,-0.25,-0.10,0.00,0.05,0.10,0.15,0.20,0.225,0.25,0.275,0.30,0.325,0.35,0.375,0.40,0.425,0.45,0.475,0.50,0.55,0.60 \
  --det_min_distances=3.0,4.0,5.0,6.0,7.0,8.0 \
  --metrics_out outputs/val_results.json
```

将验证输出的 `det_best_threshold` 和 `det_best_nms_radius` 用于测试。下面的数值是 Run 112 的实际工作点；复跑时使用本次验证选出的数值。正式评估使用原始世界坐标标注，按 0.5 m 贪心匹配，报告 Precision、Recall、F1、MODA、MODP、定位误差和 TP/FP/FN。

```bash
python src/evaluate_main.py \
  --data_root wildtrack --views 0,1,2,3,4,5,6 --device cuda \
  --model_path outputs/train_multicam_mvdet_style_v3/model_final.pth \
  --backbone mobilenet_v2 --fusion_mode confidence_v2 --bev_head_mode dilated \
  --frame_start 360 --max_frames 40 --report_detection --loss_type mse \
  --det_thresholds=0.300 --det_min_distances=7.0 \
  --metrics_out outputs/eval_results.json
```

使用同一 checkpoint 查看单帧预测热图、检测点及叠加图。

```bash
python scripts/visualize_prediction.py \
  --data_root wildtrack --device cuda --frame 0 \
  --model_path outputs/train_multicam_mvdet_style_v3/model_final.pth \
  --backbone mobilenet_v2 --fusion_mode confidence_v2 --bev_head_mode dilated \
  --output outputs/visualization
```

可视化用于定性检查，正式检测指标来自 `eval_results.json`。如遇 checkpoint 键名或形状不匹配，检查骨干、融合、检测头及训练时的输入配置。

## 自动化运行与项目资料

- [Colab Training workflow](.github/workflows/colab-train.yml) 通过 GitHub Actions 调用 [Colab 训练脚本](scripts/colab_train.py)，串联训练、验证选参、测试和可视化，保存评估 JSON、权重、日志和图像。
- [模型定义](docs/model_definition.md) 描述输入输出、模块与范围。[模型代码](src/models.py)、[训练器](src/trainer.py) 和 [检测评估](src/evaluate_main.py) 是实现入口。
- [实验记录协议](docs/experiment_iteration_protocol.md) 与 [实验目录](ai_runs/) 保存运行配置与结果。[论文阶段里程碑](https://github.com/sea-sky-web/BEV_Track-Predict/milestone/2) 汇总各项证据和收尾进度。
- [Python Smoke workflow](.github/workflows/python-smoke.yml) 提供无需 WildTrack 数据的代码检查入口。
