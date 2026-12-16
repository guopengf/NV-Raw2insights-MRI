# 冻结 FlowMoDL 的最小采样几何消融

本节描述第一轮小样本诊断。全量 B8F 与 F3 入口及后续实验见 [冻结全量对照](../../docs/Frozen_F123.md)。依赖上轮冻结实验保存的主干、B8F、D 对照和配对窗口。入口是 [ablate_geometry_quick.sh](../../scripts/ablate_geometry_quick.sh)，不会启动全量训练或调用测试集推理。

## 需要的输入

- 原始 FlowMoDL 教师权重，原训练集的清单、路径映射和现有本地环境。教师路径使用 `FLOW_TEACHER`，输出根目录使用 `FLOW_OUTPUT`。
- `FROOT` 指向上轮冻结输出，包含 `run.json`、`paired`、`velocity`、`index`、`index_T` 和 `inr`。每个参照都要有通过旧权重核验的第 10 轮 `last.pt` 和 `freeze_check.json`。
- `GNAME` 是本次独立输出目录名。配对窗口在同一文件系统内只读硬链接，元数据另存。全时相复核按压缩块只读原始训练数据及相位校正图，不写入原数据目录。

在已有项目环境中选择空闲 GPU 运行。以下命令从仓库根目录执行，首次运行使用新的实验名。

```bash
# 预先设置 FLOW_OUTPUT、FLOW_MAPPING、FLOW_MANIFEST 和 FLOW_TEACHER
export PYTHON=python
export FROOT="$FLOW_OUTPUT/quick/frozen_D_cf24d49"
export GNAME=geom_frozen_replay
export CUDA_VISIBLE_DEVICES=2
bash scripts/ablate_geometry_quick.sh check
bash scripts/ablate_geometry_quick.sh all
```

可分步运行 `prepare`、`index_T_std`、`inr_T_std`、`diagnostics`、`heads`、`endpoints`、`waveform`、`summary`。已有本轮结果可将 `GNAME` 设为 `geom_frozen_v1`，只执行 `summary` 更新汇总。若后续修改实验代码，请使用新实验名，避免混用缓存。每次运行先核验原教师、参照检查点、窗口与 mask。

## 五组新训练

| 组 | 唯一需要训练的部分 | 用途 |
| --- | --- | --- |
| index_T_std | B8F 扩展 32 + D 9872 | 标准化离散帧间距并给定总帧数 T |
| inr_T_std | B8F 扩展 32 + D 9872 | 标准化时间差并给定相同 T |
| same | 末级头 4448 | 同帧 3×3 离散邻域 |
| grid | 末级头 4448 | 同帧与前后各两帧 3×3 离散邻域 |
| coord | 末级头 4448 | 与 grid 相同的观测，连续坐标核 |

两组 D 用相同的 18 个训练窗口计算 324 条非自身邻接的均值与总体标准差。输入分别为 `(lag/20, log(T/20))`、`(20 * Δt/T, log(T/20))`，Δt 以原始帧间隔计。没有经过核实的逐帧时间戳，时间按扫描总帧数归一化。每组从同一教师出发。冻结操作在 [transfer.construct](../temporal/transfer.py) 的模型合法性检查后执行，训练器只把可训练参数交给优化器，并保持主干为 eval 状态。第 10 轮后由 [audit_freeze.py](audit_freeze.py) 比较全部主干张量、标准化缓冲区和优化器状态。

末级实验固定上轮 B8F 的所有参数，离线缓存最后一个去噪先验 z。模型输入中没有全采样标签。读出方向已作 IFFT，固定 x，仅在未采样点预测各编码的多线圈复残差。边界不做首尾环绕，缺少实测邻居时输出零。将每个实测邻居的残差乘以按编码预测、跨线圈共享的复数权重，再对有效邻居求平均。两种几何表达都带有采样率、局部采样标记、编码身份、VENC、FOV、T、整数 lag 和中心区标记。离散偏移表和连续偏移 MLP 各有 270 个参数。连续核额外利用归一化频率、FOV 尺度下的频差以及帧差占总帧数的比例。静态 UIH 也允许跨帧查询。

每步使用同一窗口同一掩码，分层抽取 4096 个未采样点，内外频各一半，频率半径阈值 0.35。按各层总点数与抽取数之比加权，优化复数残差的相对平方误差。训练 10 轮，每轮 18 步，AdamW，初始学习率 0.0005，余弦衰减到 0.000001。三个头共用相同的初始主网络和零初始化末层。打乱对照只在推理时对有效边成组置换几何向量，固定信号、实际邻居和局部 mask 标记。这一对照仍有间接几何信息。

## 决策和输出

- `geometry.csv` 在全部未采点上按扫描和倍率报告 G、频段拆分、编码与参考复差分、伴随投影、覆盖率和 SENSE 残差。`encoding_gains.csv` 记录每个速度编码相对参考编码的复差分 nRMSE 及其平方能量降幅。分母接近零的条目留空。G 取未采残差平方能量的相对下降量。
- `design.json` 在训练前设定工程筛选线。仅 Gaussian 开发集平均 G 大于 0.0001，至少 3/5 扫描平均 G 为正，且平均伴随投影收益为正，才可接入 CG。G 落后最优值不超过 0.0001 时优先同帧，其次跨帧离散。工程阈值不代表统计显著。UIH 作为静态对照。无候选通过时跳过后两项推理。
- `endpoints.csv` 记录原六帧窗口。仅对通过筛选的一组执行 `z' = z + B* ΔK`，重新计算测量残差、相位坐标和速度敏感项，执行原始第八级 CG。再次编码可能改变已采样值。主干与 CG 权重不变。推理计时包含整个八级网络和新头，排除磁盘读取和评分，按形状预热，GPU 同步。窗口速度指标按原开发流程计算。
- `waveform.csv`、`traces.csv` 只比较 B8F 与入选头。按原来八个读出切片，将全部时相按开区间六帧分块，边界重叠只保留一次，不增加模型可见时间长度。使用 corrmap 相位校正、VENC 和血管 ROI 每帧速度 P95，取曲线最大值及峰值帧误差。无收缩期标注，不能当作经标注的收缩期峰值或全血管流量。与窗口评估分表。
- `window_means.csv`、`timeline_means.csv` 的 all 先在每扫描内等权平均 R30/40/50，再对五扫描等权平均。`*_paired.csv` 中 delta 按方法值减 B8F，误差为负表示改善。图中反向计算以使正值表示改善。每组只运行一个种子，开发病例也可能已被教师见过。
- `d_kernel.csv`、`d_ranges.csv` 保存通道核的四个非零 lag、变化范围与中间帧上的有效权重。`d_rms.csv` 保存第 5 至 8 级的新增残差和对应主干特征的 RMS。
