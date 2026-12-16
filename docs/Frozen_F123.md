# 冻结 FlowMoDL 的 B8F 和 F3 全量对照

如需复现旧版冻结对照，入口  [train_b8f_f3_frozen_pair.sh](../scripts/train_b8f_f3_frozen_pair.sh) 保留两个模型。主对照 `velocity` 使用 B8F。F3 在它的第八级去噪器和 CG 之间增加一个由实测邻居驱动的复数残差头。现阶段小样本结果支持验证 F3 的速度收益，方向误差和峰值仍需单独检查。旧的 `joint` 训练入口保持原默认值。

## 运行冻结消融

当前单模型联合微调见 [集群训练说明](../README.md)。本页的两阶段命令只用于历史对照。

先按 [项目 README](../README.md) 配置依赖、原始清单和训练数据。运行环境需要已有的原始 FlowMoDL 教师。可以用映射文件，也可以用平铺病例目录 `FLOW_DATA_ROOT` 代替 `FLOW_MAPPING`。

```bash
export FLOW_TEACHER=/path/to/flowmodl_epoch0050.pt
export FLOW_MANIFEST="$PWD/experiments/paper/inputs/final_dataset_manifest.csv"
export FLOW_MAPPING=/path/to/source_mapping.csv
export FLOW_OUTPUT=/path/to/output
export CUDA_VISIBLE_DEVICES=0

bash scripts/train_b8f_f3_frozen_pair.sh --name frozen_pair --plan
bash scripts/train_b8f_f3_frozen_pair.sh --name frozen_pair
```

两阶段各自覆盖原 Train 全部 694 个扫描。每阶段默认 10 轮，每轮每扫描抽取 8 个随机窗口，共 5,552 次更新。每个窗口含 6 帧、8 个读出切片和全部四个编码。窗口位置可以重叠。各阶段用相同 seed 和相同病例、轮次的采样计划。同一病例同一轮共享一个在线生成的 Gaussian、PR4D、pseudo 或 UIH 掩码，目标 R 从 10–50 连续均匀抽取。实际倍率受整数采样点预算约束。评测需另外锁定病例和掩码，两阶段都不读取测试影像。

- 第一阶段训练 `velocity`，冻结原始 FlowMoDL 的 1,289,232 个参数。只更新 B8F 的 32 个系数，使用既有的速度感知 CG 和 CUT 差分损失。结果保存在 `$FLOW_OUTPUT/full/frozen_pair_b8f/velocity/last.pt`。
- 第二阶段核验第一阶段的完成状态、配置、教师摘要和主干全部 136 个张量，随后固定 B8F 全部 1,289,264 个参数，只更新 F3。恢复用 `$FLOW_OUTPUT/full/frozen_pair_f3/last.pt`。独立推理用 `$FLOW_OUTPUT/full/frozen_pair_f3/F3.pt`，其中已经包含 B8F 权重。
- 中断后沿用原参数并追加 `--resume`。入口会检查两个阶段各自的检查点。调整预算时另选 `--name`，例如 `--epochs 50 --x-slices 8`。更宽的读出窗口会增加显存。阶段一与阶段二使用同一精度选项。
- 只需要 B8F 时可执行 `bash scripts/train_temporal_full.sh --freeze-backbone --only velocity --epochs 10 --x-slices 8 --name frozen_pair_b8f`。已完成该阶段后，也可用以下命令仅训练指定的附加头。多个头独立优化，共用冻结先验、掩码和抽样点。

```bash
bash scripts/train_frozen_heads_full.sh --only F3 --name independent_f3 \
  --base "$FLOW_OUTPUT/full/frozen_pair_b8f/velocity/last.pt"
```

## 头部设计与监督

| 模型 | 局部核 | 实测邻域 | 新增参数 |
| --- | --- | --- | ---: |
| F1 | 离散表 | 时间 ±2 帧，每帧 3×3 | 4,448 |
| F2 | 连续坐标 MLP | 与 F1 完全相同 | 4,448 |
| F3 | 连续坐标 MLP | 时间 ±2 帧内最近 4 个实测点 | 4,448 |

固定读出位置，只在当前窗口内找邻居。F3 用归一化时空距离平方 `(20 Δt/T)² + (64 Δkz/Z)² + (128 Δky/Y)²` 排序，T 为原扫描帧数，空间偏移不再局限于 3×3。不同帧的同一实测位置可重复提供信息。距离依据采样网格，缺少可靠的逐帧物理时间戳。FOV 同时作为频率差的尺度提供给连续核。邻居由实际掩码确定，在全部读出位置、编码和线圈间复用。无有效邻居时输出零。末层零初始化。当前使用 CPU 的 cKDTree 搜索和 GPU 的复数聚合，F3 会增加推理时间。

以最后一级去噪输出 z 为先验，B 代表沿相位编码方向的无掩码 SENSE 编码。每步以相同种子分层抽取 4,096 个未采点。目标是未采位置上的 `K_full − Bz`。近中心与外围各抽一半，按各层总体与样本数之比重新加权。令 D 为三个速度编码分别减去参考编码，t 为目标残差，d 为预测残差。损失为

```text
0.5 * ||t − d||² / ||t||² + 0.5 * ||D(t − d)||² / ||Dt||²
```

两项的平方和均应用抽样权重，分母近零时跳过相应项。全采样数据只提供仿真测量、训练标签和评估参照。推理时将预测回投并加到先验上，随后重新求第八级的相位、注意力和速度感知 CG。完整模型沿用原 30 步 CG，无额外 TTA。配置见 [frozen_heads.json](../configs/temporal/frozen_heads.json)。

## 独立推理接口

从仓库根目录设置 `PYTHONPATH="$PWD/experiments/phase_cg:$PWD:$PWD/experiments/temporal"` 并导出。下例使用原数据管线已完成读出 IFFT、归一化、掩码选择及线圈图归一化的张量，形状与 [make_batch](../experiments/phase_cg/windows.py) 相同。传入单个连续时间窗口，`nt` 是整条采集的帧数，`fov` 按 x、y、z 顺序。返回归一化复数图像。需用原缩放量恢复幅度。

```python
from experiments.geometry.f_model import FrozenFlow

net = FrozenFlow.load(checkpoint_path, device="cuda:0")
image = net(y, mask, coils, rate, venc, nt=original_frame_count, fov=fov_xyz)
```

## 复核本地小样本

上面的全量流程不依赖试验缓存。复核短实验需要原始 B8F 和配套 [第一轮几何实验](../experiments/geometry/README.md) 的训练窗口、先验、旧离散头与配对分数。配置 `GROOT` 指向该轮目录，`F_OUT` 指向同级独立新目录。使用映射文件选择相同训练域。脚本不会推送任何结果或权重。

```bash
bash scripts/ablate_frozen_heads_quick.sh check
bash scripts/ablate_frozen_heads_quick.sh all
# 仅在冻结选型后，额外评估固定清单中帧数和分辨率都未见的主动脉扫描
bash scripts/ablate_frozen_heads_quick.sh stress
```

`windows_means.csv` 给出原六帧窗口上的 G、复差分收益 Gdiff、末级 CG 图像指标和残差头耗时。`waveform_means.csv` 使用相同读出切片的所有时相和相位校正图。按扫描内三档 R 等权、扫描间等权汇总。峰值是 ROI 速度每帧 P95 的最大值，不能直接视作经标注的收缩期峰值。新模型减 B8F 的误差变化小于零时代表改善。选型条件在训练前写入配置，独立的附加分辨率检查不参与选型。该检查仅针对现有清单，按受试者排除 18 个训练扫描、5 个开发扫描与测试集，限定主动脉且 T 在训练集未出现，与每种已见相位编码分辨率至少有一轴相差超过 0.10 mm。保留符合条件的 9 例，R50 配对推理。教师可能见过这些训练域扫描，不能据此推断外部测试泛化。

## 同输入复核原版 FlowMoDL、B8F 和 F3

此命令专用于前述小样本实验。要求已完成 `all` 和 `stress`，且保留相同的原版教师、读出窗口、私有路径映射和 F3 导出。全量训练可直接从原始教师开始，不依赖这些缓存。

```bash
export PAIR_DIR="$FLOW_OUTPUT/quick/FlowMoDL_F3_matched_14"
bash scripts/ablate_frozen_heads_quick.sh compare
```

单卡依次对 5 个开发扫描和 9 个补充扫描重建。同一输入在三种模型间共享掩码、归一化、线圈图和 VENC。每例取原有 8 个读出切片，覆盖全部时相，配对比较 Gaussian、UIH 与 R30、R40、R50 的 6 种组合。若有两张卡，可分别运行 `compare --shard 0` 和 `compare --shard 1`，两边完成后运行 `compare --summarize`。保持输出目录独立，变更配置或模型时使用新目录。

对照直接调用作者 FlowMoDL 的前向过程。因为输入在读取时已经沿读出轴完成 IFFT，推理只关闭重复的读出变换。运行前逐张量检查 F3 与原版主干一致，每例首个窗口检查原版和导出模型的重建等价性，还会重放已有的 96 条 B8F 和 F3 指标。

- `summary.csv` 按组、掩码、倍率和指标汇总，`paired_by_case.csv` 列出逐例变化。误差指标的正改善量为原版减 F3，SSIM 反向。相对改善用改善量除以原版均值。先平均每个扫描的条件，再等权平均扫描，以扫描为单位在组内重采样 20,000 次。
- `matched_inference.csv` 保存三组的 252 行分数，`peak_traces.csv` 提供逐帧速度 P95，`audit.json` 记录复核结果。代码见 [推理](../experiments/geometry/f_compare.py) 和 [汇总](../experiments/geometry/f_compare_report.py)。
- 两组扫描都来自原 Train。原教师可能见过这些病例，开发组也参与过选型。此对照仅适合筛选改进方案，独立测试需要另行评估。
