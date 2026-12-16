# 全量训练与配对消融

## 入口

先按 [README](../README.md) 获取依赖、固定版本的作者代码，并设置 `FLOW_MANIFEST`。使用私有路径映射时设 `FLOW_MAPPING`，使用平铺副本时设 `FLOW_DATA_ROOT`。`FLOW_OUTPUT` 默认是仓库下的 `outputs`。确保输出路径与数据目录隔离。

```bash
export FLOW_TEACHER=/path/to/flowmodl_epoch0050.pt
bash scripts/train_temporal_full.sh --plan
bash scripts/ablate_temporal_full.sh --plan
```

`--plan` 检查清单、训练集指纹、配置、预算和参数量，不启动训练，不读取 MRI 或验证权重文件。两个入口只接受全量训练，传 `--profile quick` 会报错。

| 目标 | 命令 |
|---|---|
| 仅联合模型 | `bash scripts/train_temporal_full.sh --name joint_full` |
| 全套 15 组 | `bash scripts/ablate_temporal_full.sh --name sweep_full` |
| 选定方法 | `bash scripts/ablate_temporal_full.sh --name sweep_full --only continue velocity cycle joint` |
| 恢复其中已中断的一个 | `bash scripts/ablate_temporal_full.sh --name sweep_full --only cycle --resume` |
| 同随机种子从头训练 | `bash scripts/ablate_temporal_full.sh --name scratch_full --scratch --only continue velocity joint` |

表中的首次训练命令是不同用法。不要对已完成的同名变体再次启动。队列按顺序在一张卡上依次运行，每个模型从同一份初始化独立开始。可在不同进程用不同 `CUDA_VISIBLE_DEVICES` 和互不重叠的 `--only` 分配模型。每个进程使用一张卡，单个模型没有自动分布式并行。

## 训练数据与采样

- [common.json](../configs/common.json) 固定训练集指纹、seed 2026 和采样策略。[full.json](../configs/full.json) 指定 694 例每轮各 8 个动态窗，T=6、X=64，50 轮，每个模型共 277,600 次更新。模型在全部四编码和完整 Z、Y 上重建。时间窗开放且连续，按原始帧号与原 T 构造坐标。不会把一段局部六帧重标成完整周期。
- [在线采样器](../experiments/paper/common/online_sampling.py) 与 `NV-Raw2insights-MRI` 的 `haosen/baselin_ablation` 分支使用同一份四种模式实现。每例每轮以 seed、epoch 和病例标识抽取一次模式与浮点目标倍率，随后生成完整时间范围的欠采样掩模。每帧采样点数为 `floor(Z*Y/R)`，因此实际倍率可能略高于目标值。Gaussian、PR4D、pseudo 各帧变化，UIH 为静态二维掩模。读出轴全采，同一例本轮的各窗口、编码、线圈与辅助分支用同一个采样实例。
- [读取路径](../experiments/phase_cg/full_data.py) 在线从 `kdata_full.mat` 取窗，训练时施加掩模。全量训练不需要预制各倍率文件或预建小样本缓存。相同病例、epoch、seed 对应相同采样，断点恢复从相同病例和窗口位置继续。训练集没有内部验证折，正式组不按测试集选轮。
- 正式配置对不同矩阵的显存需求不同。先用独立运行名与 `--pause-step 1` 做单步试跑，例如 `bash scripts/train_temporal_full.sh --name memory_check --pause-step 1`。若要减少显存，统一设 `--x-slices 8` 并换名。读出宽度改变不会减少参与训练的病例。单步试跑不能保证所有尺寸均能装入显存。

## 模型与对照

[模型配置](../configs/temporal/experiments.json) 包含 D、E 和微调选项。[全量队列](../configs/temporal/full_suite.json) 定义实验顺序、配对和单模型默认项。[网络](../experiments/temporal/network.py) 保留独立八级 FlowMoDL 和原有五点时间卷积。D 使用 64→16→64 的局部残差，E 使用逐帧低频多线圈观测及相对相位。两个模块均在后四级修正先验，再进入同一 [速度感知 CG](../experiments/phase_cg/velocity_cg.py)。单次求解期间速度度量固定。E 不访问额外的全采标签。联合版共享坐标 MLP，合计 1,304,720 个参数。

| 名称 | 比较目的 |
|---|---|
| `continue` | 同预算 FlowMoDL。默认从教师初始化，`--scratch` 时为随机初始化的 E0 |
| `cut`、`velocity_only` | 分别测 CUT 差分损失和不带 CUT 的速度感知 CG |
| `phase`、`metric`、`velocity` | 皆带 CUT，依次是 B5、B8 和含流动显著性的 B8F |
| `discrete`、`index`、`index_T`、`inr` | B8F＋D。分别使用滞后表、等容量索引核、索引加 T、连续时间核 |
| `cycle_local`、`cycle` | B8F＋E。相同离散聚合，分别只给局部观测与全部时相 |
| `cycle_index`、`cycle_inr` | B8F＋E。比较同容量索引核与连续时间核 |
| `joint` | B8F＋连续时间 D＋连续时间 E |
| `inr_plain` | 额外可选的普通连续卷积对照，通过 `--only` 单独指定 |

`--teacher` 或 `FLOW_TEACHER` 提供原始 FlowMoDL 权重，仅严格载入主干，新增投影零初始化。`--resume` 按本次训练签名恢复权重、优化器、调度器和步数。换配置、预算、教师、输入或代码时使用新运行名。`--scratch` 采用原全量学习率和课程，恢复时保留该标志。

## 小样本冻结主干对照

设置同一份 `FLOW_TEACHER`，保留 `--profile quick`。每组从该教师独立初始化，使用相同的 18 个训练窗口和 5 个开发窗口。下面的命令按顺序训练 5 个变体，每组 10 轮、180 次更新。

```bash
Q=(--profile quick --name frozen_d_pilot --epochs 10)
bash scripts/temporal.sh train "${Q[@]}" --freeze-backbone --only velocity discrete index index_T inr --plan
bash scripts/temporal.sh train "${Q[@]}" --freeze-backbone --only velocity discrete index index_T inr
```

`--freeze-backbone` 将八级 FlowMoDL 的 1,289,232 个参数固定并设置为评估模式，涵盖去噪器、FiLM 和原有的 CG 权重。保留跨级反向传播，仅把新增参数交给 AdamW，初始学习率取 `new_lr`。冻结时 `done.json` 中的 `parameters` 和日志中的 `trainable` 均指本轮可训练参数数目。推理仍需加载完整模型。

| 变体 | 可训练参数 | 模型总参数 |
|---|---:|---:|
| `velocity` | 32 | 1,289,264 |
| `discrete` | 8,304 | 1,297,536 |
| `index`、`index_T`、`inr` | 9,904 | 1,299,136 |

训练和恢复时保留 `--freeze-backbone`，使用独立的运行名。原始教师的固定基线可用 `baseline` 评估。`continue`、`cut` 冻结后均无可训练参数。整例推理使用 `last.pt` 和原有的 `infer` 或 `test` 入口，无需传入训练开关。比较冻结策略时固定轮次、病例、掩码、分窗和评分方式，另以冻结版 `velocity` 衡量各 D 分支的增量。只在开发集选择超参数。

## 日志、评价与复现

正式结果写到 `$FLOW_OUTPUT/full/<name>/<variant>/`。`status.json` 和 `history.csv` 记录进度、耗时与显存。`last.pt` 用于恢复。每 5 轮和末轮保存模型快照。报告同预算差异时使用同一轮的模型，并把冻结教师单列。比较整病例必须固定病例、掩模、归一化、重建窗口和评价口径。官方打分依赖另行提供的论文评价仓库 `FLOW_PAPER_ROOT` 及其评价工具。训练本身不依赖该仓库。

缩减实验的 `compare` 工具按病例、窗口、倍率检查配对，仅用于有开发集的 quick 或 scale 运行。`--reference continue` 指定同预算基线，`--reference frozen` 需要预先对同一批窗口运行 `baseline`。加 `--effects` 会根据配置中有完整结果的配对，写出 `effects_last.csv`，包括各自均值、改善幅度和改善例数。`reduction` 为对照误差减候选误差，正值表示改善。`paired_*` 表格中的 `delta` 方向相反。重复倍率不算新病例。全量组没有开发集，不能用训练损失替代重建指标。

```bash
export PYTHONPATH="$PWD/experiments/phase_cg:$PWD:$PWD/experiments/temporal"
OMP_NUM_THREADS=1 python -B -m unittest discover -s experiments/phase_cg -v
OMP_NUM_THREADS=1 python -B -m unittest discover -s experiments/temporal -v
```
