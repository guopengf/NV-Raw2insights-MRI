# 4D Flow · 共模与差分 CG、采集条件与相位输运

## 从头开始的匹配实验

入口为 [train_condition_scratch.sh](../scripts/train_condition_scratch.sh)，配置见 [condition_scratch.json](../configs/temporal/condition_scratch.json)。先按 [README](../README.md) 安装作者依赖，设置 `PYTHON`、`FLOW_OUTPUT` 和训练数据映射。这个入口不读取 `FLOW_TEACHER`，不加载外部模型，也不会把上一组的模型作为下一组起点。

```bash
# 只校验元数据、总步数和模型参数量
bash scripts/train_condition_scratch.sh --plan
# 在计划中额外显示可选的 FM
bash scripts/train_condition_scratch.sh --plan --only S0 S1 S2 S3 S4 S5 S6
# 读 Train 文件属性和采集参数，检查完即退出
bash scripts/train_condition_scratch.sh --check-inputs
```

| 组别 | 相对于上一行的增量 | 可训练参数 |
|---|---|---:|
| S0 | 原版 FlowMoDL 架构、复合监督与逐级监督 | 1,289,232 |
| S1 | 加入未采样点的 CUT 编码差分损失 | 1,289,232 |
| S2 | 八级 B8F 速度度量与血流空间调制 | 1,289,264 |
| S3 | 末级 F3 与复数、编码差分残差监督 | 1,293,712 |
| S4 | 观测残差触发共模与差分数据加权 | 1,293,712 |
| S5 | 第 7、8 级共享的残差 FiLM | 1,296,656 |
| S6（可选） | 末级相位 Flow Matching 与辅助监督 | 3,237,942 |

每组独立重置相同随机种子，复用原 Train 分组与匹配的帧、切片、采样图、学习率和噪声日程。S0 采用相同的数据协议。S3 的差额包含 F3 和相应的监督，S5 的差额包含整套条件，逐级差额具有顺序依赖。S6 比 S5 多 1,941,286 个参数，仅此差额无法隔离输运目标的收益。要证明 FM 的独立价值，还需匹配容量、训练代价、初值和调用次数的直接回归与递归对照。

以下命令会实际开始训练，按目的选择一条。多组顺序运行，单个作业使用单 GPU。

```bash
# 默认六组
bash scripts/train_condition_scratch.sh --name ladder
# 只运行完整 Condition，使用单独的输出目录
bash scripts/train_condition_scratch.sh --name conditioned --only S5
# 显式加入可选的输运模型
bash scripts/train_condition_scratch.sh --name transport --only S6
# 仅在同组存在匹配的 last.pt 时恢复
bash scripts/train_condition_scratch.sh --name conditioned --only S5 --resume
```

- 使用完整原 Train 的 694 次扫描。训练清单按原有指纹核验，不读正式测试影像。中心和编号组合与正式分组有重叠时会报告计数。该代理不能证明身份独立，论文分析还需按患者身份确认分组。这里沿用原始划分。
- 原有从零训练日程为 50 轮，每轮 694 × 8 = 5,552 步，每窗连续 6 帧、8 个读出位置，最多 30 步 CG。可用 `--epochs` 和 `--x-slices` 全组一致地调整预算。每轮每例随机选择 Gaussian、PR4D、pseudo 或 UIH，名义 R 在 10 至 50 连续抽样。所有主干层参与更新。
- 默认在已采样点施加相对二范数为 0、1.5%、0、6% 的复高斯扰动并重新归一化。窗口序号和轮次决定扰动强度。保留干净目标，与输入同步缩放。该模拟仅用于应力测试，不能视为已标定的扫描仪噪声。`--clean` 禁用全部额外扰动，适用于所有组。干净数据可能从不触发 S4，需结合日志的 `trigger` 解释结果。
- 训练目录为 `$FLOW_OUTPUT/full/<name>/<stage>/`。`last.pt` 包含优化器等状态，`epoch_XX.pt` 可直接用于推理。完成多组中的部分组别后，只选未运行的组或对未完成组单独指定 `--resume`。保持训练代码、数据、配置和输出目录一致。

## 加载模型

[模型类](../experiments/geometry/condition_flow.py) 同时支持本地既有的 `Condition_Dual_epoch01.pt`、`Dual_epoch40.pt` 和上述从零训练的快照。仓库不含权重和患者数据。调用前在仓库根目录设置模块搜索路径。

```bash
export PYTHONPATH="$PWD/experiments/geometry:$PWD/experiments/phase_cg:$PWD:$PWD/experiments/temporal"
```

```python
import torch
from condition_flow import ConditionFlow

net = ConditionFlow.load(path, device="cuda:0")
with torch.inference_mode():
    image, info = net(
        y, mask, coils, rate, venc, nt=nt, fov=fov_xyz_mm,
        descriptor=dict(mask=acquired_tzy, ts=tile_indices, anatomy=organ,
                        family=mask_family, spacing_xyz_mm=spacing_xyz_mm),
        details=True, seed=2026,
    )
```

`y` 为实测线沿读出方向中心正交 IFFT 一次、按实测复数 RMS 归一化后的 `[1,4,C,T,Z,Y,X]` 复数张量。`mask` 为 `[1,1,1,T,Z,Y,1]` 共享二值掩码，`coils` 为线圈维归一化的 `[1,C,Z,Y,X]` 复数图。`rate` 为单元素浮点张量，`venc` 为编码次序下的 `[1,3]` 浮点张量，单位 cm/s。输出 `[1,4,T,Z,Y,X]`，恢复物理幅度需乘回输入尺度。

`nt` 为原采集总帧数。`acquired_tzy` 只含可见采样点，时间范围为整次扫描，`tile_indices` 是当前窗口在其中的帧索引。保留采样线实验必须同步扣除掩码及信号。实测采样家族无法确定时传 `"unknown"` 并按实际格点数与采样数的比值传 `rate`。可用 `nominal_R=None` 显式标记名义倍率缺失，复现原实测流程时省略此项。字典中的可选 RR 和方向矩阵在旧权重的训练中按缺失处理。输入字段见 [condition_adapter.py](../experiments/geometry/condition_adapter.py)。

## 物理与图像条件如何进入网络

1. 先用 30 步无正则 CG 探测整体及参考编码差分的相对观测残差。任一超过配置阈值即触发，阈值来自既有 Train 拟合子集的校准，当前实现仅支持共用掩码和线圈图的四编码采集。每个窗口只判定一次。
2. 令 $P=\mathbf{1}\mathbf{1}^\top/4$，触发时使用 $W=P+(I-P)/16$，否则使用 $I$。数据项为 $\|W^{1/2}(Ax-y)\|^2$。在八级 CG 中同步加权左侧正规算子、初始乘积和右侧回投。编码权重在每次求解内固定且正定，保留 B8F 的先验度量。这里的 1/16 是差分**数据项**的权重。
3. 旧的第 40 轮推理包触发时读取包内原版的 208 个固定 λ 系数。新脚本满足完全从零初始化，触发与未触发路径共享本组学到的逐级 $\lambda_k(R)$，不加载这 208 个参数。S4 因而专门检验编码加权，无法直接复现实验包的原版 λ 锚点效果。
4. 原始 log R 调制继续生效。器官、采样家族、倍率、VENC、时空几何、线圈数、逐帧掩码特征及两项探测残差生成额外的逐帧逐通道参数。仅在第 7、8 级去噪器的入口卷积后及每个残差块后叠加 $h'=(1+0.1\tanh a)h+0.05\tanh b$。共享 MLP 的输出层初始为零。FiLM 始终生效，训练后没有性能不降保证。

[FiLM，AAAI 2018](https://aaai.org/papers/11671-film-visual-reasoning-with-a-general-conditioning-layer/) 支持按条件预测通道仿射参数。[FlowMoDL 原文 2.2 节](https://arxiv.org/html/2608.25828v1#S2.SS2) 描述入口特征及后续残差块的调制和 λ 的独立条件化。只选末两级、参数共享、扰动阈值及差分系数均属于本项目的实验选择。

## 可选相位 Flow Matching

[实现](../experiments/geometry/phase_matching.py) 按 [Luo 等，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Luo_Optical_Flow_Matching_Reframing_Optical_Flow_as_Continuous_Transport_Dynamics_CVPR_2026_paper.pdf) 的式 7 至 9 和算法 1、2 独立编写。实现时[作者仓库](https://github.com/LA30/OFM)仅有说明。保留可学习起点、随机插值、三角速度关系、全程固定的初始偏移与 Euler 更新。面向 MRI 替换了图像对、像素位移、Twins-SVT 编码器和空间匹配。代码没有预训练的光流权重。

在 F3 之后和最后一级 CG 之前，预测三个相对参考编码的相位修正。把无修正设为 $x_i=0$。目标 $d$ 是参考复图与当前先验的编码相位差之差，取主值。以固定相位坐标计算 $x_0=x_\ell+\sigma\epsilon$ 和 $x_s=(1-s)x_0+sd$。三维空间卷积、心动时间卷积和低分辨率跨帧注意力生成 $x_\ell$ 及上下文。时间条件递归解码器读取候选相位与伴随图的局部复相干特征，输出代理位移 $\hat d$。

训练的辅助项在均匀抽取的 $s$ 上拟合 $d$，另给粗预测 0.25 倍的监督，弱参考信号降低权重。主重建路径只依赖观测，逐步更新 $x\leftarrow x+(\hat d-x_0)/K$，默认 $K=4$。按四编码幅值平方移除共同相位旋转，再交给 B8F CG。推理不需要目标、分割或参考插值路径。算法时间与心动时间相互独立，场的单位是相位弧度，不能直接解释为血流速度。主值坐标不会自动解决超过 VENC 的相位折返。

## 本地单元测试

设置上面的 `PYTHONPATH` 后执行 `"$PYTHON" -B experiments/geometry/test_condition_flow.py -v`。合成数据检查共同初始化、采样隔离、读入静态和动态掩码、CG 权重、TVS 积分、相位旋转、损失可微性与严格加载。测试不创建优化器，也不对权重执行更新。
