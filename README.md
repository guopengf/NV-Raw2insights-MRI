# 4D Flow MRI 重建 · 速度感知数据一致性与实测邻域 k 空间残差校正

**从零训练的逐模块消融**用 [scripts/train_condition_scratch.sh](scripts/train_condition_scratch.sh)。各组独立随机初始化，默认从 FlowMoDL 到共模与差分 CG 加 Condition。额外的相位 Flow Matching 仅在指定 S6 时启用。查看[训练计划、模型加载与方法说明](docs/4DFLOW_CONDITION.md)。先用 `bash scripts/train_condition_scratch.sh --plan` 检查组别，无需权重，也不启动训练。

**原有 B8F + F3 联合微调**继续用 [scripts/train_b8f_f3_full.sh](scripts/train_b8f_f3_full.sh)。它加载原版 [FlowMoDL](https://github.com/tgottwald/FlowMoDL) 权重，从第一步起同时更新主干和两个新增模块。下面的单模型说明仍适用于该入口。

## 这个模型做了什么

实验名 `B8F_F3` 表示在八级 FlowMoDL 里加入下面两项改动。每一级先做时空去噪，再用共轭梯度法（CG）求解与实测 k 空间一致的复数图像。四个编码分别是一个参考编码和三个速度编码。

| 组成 | 在网络中的位置与作用 | 可训练参数 | 初始学习率 |
|---|---|---:|---:|
| 预训练 FlowMoDL 主干 | 8 级独立时空去噪器和原有数据一致性参数，全部微调 | 1,289,232 | 3e-5 |
| [速度感知 CG，含血流注意力](experiments/phase_cg/velocity_cg.py)（B8F） | 每一级结合病例的 VENC、三个速度编码与参考编码的相位差，调整数据一致性求解中不同速度方向的惩罚强度。用当前先验估计血流显著区域，每级学习 4 个系数。 | 32 | 5e-4 |
| [实测邻域复数残差头](experiments/geometry/f_heads.py)（F3） | 在第 8 级去噪和最后一次 CG 之间，对每个未采点，在当前窗口的同帧及前后最多 2 帧内找最近的 4 个实测点。连续坐标网络根据时空距离、编码和信号特征预测复权重，聚合实测残差，再将校正量回投到图像。 | 4,448 | 5e-4 |

合计 **1,293,712 个可训练参数**。新增的 CG 系数和残差头输出层从零初始化，使起点与预训练主干的重建对齐。训练保留八级图像、速度及方向深监督和 CUT 编码差分损失。末级还使用复数残差与编码差分残差各占一半的辅助损失，默认乘 0.03。前向重建覆盖全部未采点，只有这项辅助监督按窗口分层抽取最多 4,096 个点。标签和分割只用于训练监督及窗口选择。

## 1. 准备集群环境

从本分支根目录运行。下例使用 Linux、Python 3.12 和 CUDA 12.4 对应的 PyTorch。可按集群的驱动与软件镜像调整安装命令。代码会复用仓库中锁定版本的两个作者库。已有这些依赖的环境可直接指定自己的 Python。

```bash
git clone --single-branch --branch 4DFlow_improvement \
  git@github.com:guopengf/NV-Raw2insights-MRI.git
cd NV-Raw2insights-MRI
conda create -y -n flow-joint python=3.12 pip
conda activate flow-joint
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m experiments.paper.bootstrap --fetch-authors --install-deps
export PYTHON="$PWD/experiments/paper/.venv/bin/python"
export PYTHONNOUSERSITE=1
"$PYTHON" -m pip check
```

仓库沿用 [原对照分支](https://github.com/guopengf/NV-Raw2insights-MRI/tree/haosen/baselin_ablation) 的作者代码、清单与采样套件。如果已有该环境，确认所用提交包含本页的单模型训练入口，再使用 `python -m experiments.paper.bootstrap --fetch-authors` 检查作者库。

## 2. 在作业环境设置数据和权重

每次提交作业都要让计算节点继承这些环境变量。将示例路径替换成计算节点可见的实际路径。教师权重由项目组单独提供，原始 MRI 和路径映射也由集群提供。使用独立的可写输出目录并保留断点，避开数据目录、`/media` 和 `/mnt/nas`。

```bash
export PYTHON="$PWD/experiments/paper/.venv/bin/python"
export PYTHONNOUSERSITE=1
export FLOW_TEACHER=/path/to/flowmodl_epoch0050.pt
export FLOW_OUTPUT=/path/to/persistent_training_outputs
export FLOW_DATA_ROOT=/path/to/final/4DFlow
unset FLOW_MAPPING
```

- 上例使用平铺目录，每例按 `$FLOW_DATA_ROOT/<case_id>/` 组织，包含 `kdata_full.mat`、`coilmap.mat`、`segmask.mat`、`params.csv`。
- 若数据分散在多处，改用 `unset FLOW_DATA_ROOT` 和 `export FLOW_MAPPING=/path/to/source_mapping.csv`。映射文件的 `target_file` 对应原清单，`source_file` 为计算节点能读取的绝对路径，另需 `size_bytes` 和 `shape` 两列。
- 若原清单中的路径可直接读取，取消上述两项。默认清单为 `experiments/paper/inputs/final_dataset_manifest.csv`，可用 `FLOW_MANIFEST` 指定其外部副本。保留原始分组和完整 694 例 Train。

## 3. 预检并启动单模型训练

使用**单进程、单 GPU**。由调度器分配可见 GPU，进程默认使用 `cuda:0`。在仓库根目录执行。

```bash
# 核对分组、总步数和可训练参数量，不读取 MRI
bash scripts/train_b8f_f3_full.sh --name joint_f3 --plan

# 检查 Train 文件存在且非空、病例元数据和原版 136 个权重张量
bash scripts/train_b8f_f3_full.sh --name joint_f3 --check-inputs

# 在已分配 GPU 的作业里运行
bash scripts/train_b8f_f3_full.sh --name joint_f3
```

如果通过 Slurm 排队，可用下列命令**代替上面的正式启动命令**，按集群要求补充分区、账号、CPU、内存和时限。工作目录及数据路径需能在计算节点访问。

```bash
sbatch --job-name=flow-joint --gres=gpu:1 --export=ALL --chdir="$PWD" \
  --wrap='bash scripts/train_b8f_f3_full.sh --name joint_f3'
```

预期日志为 `ONE joint model`、`FlowMoDL (unfrozen)` 和 `trainable=1,293,712`。每轮 694 个扫描，每扫描 8 个随机窗口，共 **5,552 次更新**。默认 10 轮，合计 **55,520 次更新**。每个窗口含 6 个连续时相、8 个读出切片、全部四编码和线圈。每级最多 30 步 CG。

每个扫描每轮在线生成一张全时序采样图，从 Gaussian、PR4D、pseudo、UIH 选择一种。目标加速倍率在 **[10, 50] 连续均匀采样**，实际倍率受整数采样点预算约束。同一扫描本轮的所有窗口、编码、线圈和读出切片共享该图。训练只使用原 Train。

## 4. 试跑、续训与导出

如需先确认显存，在首次正式启动时加 `--pause-step 1`。这会保存真实的第一步。继续同一作业或中断恢复时使用下列命令。不同矩阵和线圈数的显存需求会变化。

```bash
bash scripts/train_b8f_f3_full.sh --name joint_f3 --resume
```

保留同一版本、配置、数据布局和输出目录。默认第 1 步、每 25 步和每轮末保存断点。若需更小的读出窗口，用新名字启动，例如 `--name joint_f3_x4 --x-slices 4`。调整轮数可用 `--epochs 20`，续训时沿用相同选项。支持 `--fp32` 禁用 BF16。

模型文件位于 `$FLOW_OUTPUT/full/joint_f3/B8F_F3/`。

| 文件 | 用途 |
|---|---|
| `last.pt` | 续训断点，含主干、CG、残差头和优化器、调度器状态 |
| `history.csv`、`status.json` | 训练损失、耗时和状态 |
| `F3.pt` | 训练完成后导出的完整联合模型，含微调过的主干。可用 [FrozenFlow.load](experiments/geometry/f_model.py) 做推理。类名表示推理时关闭梯度。 |

[联合训练代码](experiments/geometry/f_joint.py) · [联合微调配置](configs/temporal/joint_f3.json) · [采样配置](configs/common.json) · [残差头配置](configs/temporal/frozen_heads.json)

[历史冻结消融](docs/Frozen_F123.md) 和 [原九组对照](experiments/paper/README.md) 保留独立入口。下方原项目说明涉及其他训练流程，此次集群任务到此结束。

---

<!-- # NV-Raw2Insights-MRI

[![License](https://img.shields.io/badge/Code-Apache%202.0-blue.svg)](LICENSE)
[![Weights](https://img.shields.io/badge/Weights-NVIDIA%20Open%20Model-green.svg)](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Model-yellow.svg)](https://huggingface.co/nvidia/NV-Raw2Insights-MRI)
[![Paper](https://img.shields.io/badge/arXiv-2512.17137-red.svg)](https://arxiv.org/abs/2512.17137)

Universal MRI reconstruction from undersampled k-space. A single model handles diverse protocols, anatomies, contrasts, and acceleration factors without task-specific fine-tuning.

<p align="center">
<img width="900" alt="NV-Raw2Insights-MRI" src="https://github.com/user-attachments/assets/27ce9dea-c592-4dd5-b984-38542e1cf8e6" />
</p>

## Overview

NV-Raw2Insights-MRI is built on the Scalable Deep Unrolled Model (SDUM) framework. It combines a Restormer-based cascaded unrolled architecture with learned coil sensitivity estimation, sampling-aware weighted data consistency, and universal conditioning on protocol metadata. Trained on heterogeneous data from CMRxRecon2024, CMRxRecon2025, and fastMRI brain datasets, a single model achieves state-of-the-art results across cardiac, brain, and knee MRI reconstruction.

This project was conducted by NVIDIA in collaboration with the [CMRxRecon Team](https://github.com/CmrxRecon), [Fudan University](https://hupi.fudan.edu.cn/en/), and [Johns Hopkins University](https://profiles.hopkinsmedicine.org/provider/shanshan-jiang/2777746).

## News

- **[March 2026]** — Released NV-Raw2Insights-MRI as part of the NVIDIA MedTech Open Models
- **[February 2026]** — Achieved 1st place across all four tracks in the [CMRxRecon2025 Challenge](https://www.synapse.org/Synapse:syn59814210/wiki/634966) without task-specific fine-tuning

## Model Variants

| Model | Cascades | Parameters | HuggingFace | License |
|-------|:--------:|:----------:|-------------|---------|
| [NV-Raw2Insights-MRI-Small](https://huggingface.co/nvidia/NV-Raw2Insights-MRI) | 6 | 230M | [Download](https://huggingface.co/nvidia/NV-Raw2Insights-MRI) | [NVIDIA Open Model](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |
| [NV-Raw2Insights-MRI-Base](https://huggingface.co/nvidia/NV-Raw2Insights-MRI) | 18 | 760M | [Download](https://huggingface.co/nvidia/NV-Raw2Insights-MRI) | [NVIDIA Open Model](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |
| [NV-Raw2Insights-MRI-Large](https://huggingface.co/nvidia/NV-Raw2Insights-MRI) | 34 | 1.4B | [Download](https://huggingface.co/nvidia/NV-Raw2Insights-MRI) | [NVIDIA Open Model](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |

Checkpoints are automatically downloaded from [HuggingFace](https://huggingface.co/nvidia/NV-Raw2Insights-MRI) when not provided locally.

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Inference

```bash
python scripts/inference.py \
  -c configs/nv_raw2insights_mri_base.json \
  -i example \
  -o outputs/example_output_base
```

For multi-GPU inference:

```bash
torchrun --nproc_per_node=8 scripts/inference.py \
  -c configs/nv_raw2insights_mri_base.json \
  -i /path/to/input \
  -o /path/to/output
```

## Documentation

| Guide | Description |
|-------|-------------|
| [Setup](docs/setup.md) | Full installation guide |
| [Inference](docs/inference.md) | Inference options, configs, multi-GPU |
| [Training](docs/training.md) | Training and fine-tuning guide |

## Performance

### Model Scaling (PSNR vs cascade depth)

| Cascades (T) | PSNR (dB) | Parameters |
|:------------:|:---------:|:----------:|
| 1 | 28.73 | 42M |
| 3 | 30.21 | 126M |
| 6 | 32.09 | 253M |
| 10 | 32.54 | 422M |
| 18 | 33.18 | 759M |

### Inference Compute (per slice, NVIDIA H100, T=18)

| Input Size | Time (s) | Memory (GB) |
|:----------:|:--------:|:-----------:|
| 128x128 | 0.32 | 4.78 |
| 256x256 | 1.03 | 6.07 |
| 256x512 | 2.06 | 7.98 |
| 328x512 | 2.67 | 9.26 |
| 328x640 | 3.30 | 9.62 |
| 328x768 | 3.97 | 10.83 |

## License

| Component | License |
|-----------|---------|
| Source code | [Apache 2.0](LICENSE) |
| Model weights | [NVIDIA Open Model License](LICENSE.weights) |

This project will download and install additional third-party open source software projects. Review the license terms of these open source projects before use.

## Citation

```bibtex
@article{wang2025sdum,
  title={SDUM: A Scalable Deep Unrolled Model for Universal MRI Reconstruction},
  author={Wang, Puyang and Guo, Pengfei and Chai, Keyi and Zhou, Jinyuan and Xu, Daguang and Jiang, Shanshan},
  journal={arXiv preprint arXiv:2512.17137},
  year={2025}
}
```

Please also cite the [CMRxRecon dataset](https://www.synapse.org/Synapse:syn59814210/wiki/) papers.

## Resources

- [SDUM Paper](https://arxiv.org/abs/2512.17137) — arXiv
- [HuggingFace Model](https://huggingface.co/nvidia/NV-Raw2Insights-MRI) — Weights and model card
- [CMRxRecon2025 Challenge](https://www.synapse.org/Synapse:syn59814210/wiki/634966) — Benchmark -->

# 4D Flow Aorta MRI Finetuning Usage

This branch adapts NV-Raw2insights-MRI for 4D Flow Aorta MRI reconstruction.

The expected raw data layout is:

```text
/data/CMRx4DFlow2026-ChallengeData/R1R2/TaskR1R2/ValidationSet/Aorta/
  Center007/
    GE_30T_Architect/
      P076/
        coilmap.mat
        kdata_full.mat
        kdata_ktGaussian10.mat
        kdata_ktGaussian20.mat
        kdata_ktGaussian30.mat
        kdata_ktGaussian40.mat
        kdata_ktGaussian50.mat
        usmask_ktGaussian10.mat
        usmask_ktGaussian20.mat
        usmask_ktGaussian30.mat
        usmask_ktGaussian40.mat
        usmask_ktGaussian50.mat
```
run `generate_4dflow_ktgaussian_train.py` to generate undersampled kspace and masks:
```
python scripts/generate_4dflow_ktgaussian_train.py   --root path/to/TrainSet/Aorta   --accelerations 10,20,30,40,50   --overwrite
found 138 patients under /data/CMRx4DFlow2026-ChallengeData/R1R2/TaskR1R2/TrainSet/Aorta
```

The 4D Flow k-space shape is expected to be:

```text
(enc, t, coil, kz, ky, kx)
```

This code uses a 1D centered IFFT along `kx`, then treats `x` like the slice dimension used by the original model:

```text
(enc, t, coil, kz, ky, kx)
-> IFFT along kx
(enc, t, coil, kz, ky, x)
-> transpose
(enc, t, x, coil, kz, ky)
```

Each velocity encoding `enc` is split into separate training samples, so the model still sees the original 5D-style input:

```text
(t, x, coil, kz, ky)
```

## Important

Do not write outputs into the raw data directory.

Avoid using any output path under:

```text
/data/CMRx4DFlow2026-ChallengeData/
```

Use a workspace, scratch folder, or experiment folder instead, for example:

```text
outputs/4dflow/4dflow_finetune_ckpts/
outputs/
```

## Unified Multi-Organ Train/Val/Test Split

`scripts/tools/create_4dflow_unified_split.py` combines the local R1R2 TrainSet and the
R1R2, S1, and S2 Validation/TestSet_ALL patient pools into a single patient-level
train/validation/test definition. It does not copy or modify the raw MAT files. When
explicitly applied, it creates real output patient directories containing relative
symbolic links to the existing data files.

The provided config is:

```text
configs/4dflow_unified_split_70_15_15.json
```

It describes seven read-only source datasets:

```text
TaskR1R2/TrainSet       138 Aorta patients
TaskR1R2/ValidationSet   32 Aorta patients
TaskR1R2/TestSet_ALL    27 Aorta patients
TaskS1/ValidationSet    40 Aorta patients
TaskS1/TestSet_ALL      60 Aorta patients
TaskS2/ValidationSet    40 multi-organ patients
TaskS2/TestSet_ALL      80 multi-organ patients
```

The combined pool has 417 patients: 297 Aorta patients and 30 patients for each of
Carotid, Cerebrovascular, PortalVein, and RenalArtery. The default 70/15/15 allocation
therefore contains 292 train, 63 validation, and 62 test patients after deterministic
largest-remainder rounding.

On HEL, the configured R1R2 TrainSet already contains the 138 fully sampled targets,
coil maps, segmentation masks, and all five `ktGaussian` acceleration pairs. The config
therefore points `root` and `prepared_root` to the same tree. This preserves the raw
identity/data-root distinction while avoiding a redundant prepared mirror.

### Split rules

- A patient is the indivisible unit. All four VENC encodings, time frames, slices, and
  available acceleration factors from that patient stay in the same split.
- Organ is the primary, exact quota dimension. Integer quotas are selected with a
  largest-remainder allocation while preserving the exact overall split sizes.
- Center, organ-center pair, scanner, original task/split, and acceleration-coverage
  profile are optimized jointly over deterministic seeded search trials.
- Groups with at least `coverage_min_cases` receive an objective penalty when absent
  from a split. Very small centers cannot always appear in all three splits.
- Reusing the same config and seed produces the same patient assignment.
- Original task and source split remain in the manifest and unique patient link name,
  but R1R2/S1/S2 are no longer the top-level training partitions.

The expected default organ quotas are:

```text
Organ               Train     Val    Test
Aorta                 208  44 or 45 45 or 44
Each 30-case organ      21  4 or 5  5 or 4
Total                  292      63      62
```

Integer ties are deterministic. Changing the seed may exchange which organs receive the
extra validation or test patient while retaining the total and train quotas.

### Plan-only usage

The default command inventories and validates the inputs and writes a split plan. It
does not create patient links:

```bash
python scripts/tools/create_4dflow_unified_split.py \
  --config configs/4dflow_unified_split_70_15_15.json
```

The default output root is outside the raw challenge directory:

```text
~/healthcareeng_monai/datasets/CMRx4DFlow2026-unified-70_15_15-seed20260914
```

Override it without editing the config when needed:

```bash
python scripts/tools/create_4dflow_unified_split.py \
  --config configs/4dflow_unified_split_70_15_15.json \
  --output-root /path/to/safe/unified-multiorgan-v1
```

Plan-only mode writes:

```text
inventory.jsonl       source inventory before assignment
split_manifest.json   complete assignment and provenance
split_manifest.csv    tabular assignment for manual review
split_summary.json    split counts and all stratification distributions
training_paths.json   data_path_train/data_path_val/data_path_test organ roots
```

Review `split_summary.json` and `split_manifest.csv` before materializing the view.

### Create the symlink view

Only `--apply` creates real patient directories and their file links:

```bash
python scripts/tools/create_4dflow_unified_split.py \
  --config configs/4dflow_unified_split_70_15_15.json \
  --apply
```

The resulting layout is compatible with the current `Center*/Scanner*/Patient*`
discovery logic when each organ directory is supplied as a data root:

```text
<output_root>/
  train/<organ>/<center>/<scanner>/<unique_patient>/<linked source files>
  val/<organ>/<center>/<scanner>/<unique_patient>/<linked source files>
  test/<organ>/<center>/<scanner>/<unique_patient>/<linked source files>
```

`unique_patient` contains task, original split, organ, center, scanner, and patient ID.
This prevents repeated names such as `P001` from colliding and also keeps current
windowed-HDF5 patient keys unique across organ roots. Existing non-matching links or
regular files are never overwritten. Reapplying an unchanged plan is idempotent.
Using real patient directories instead of directory symlinks keeps newly created
sidecars or outputs in the unified view. The linked source files must still be treated as
read-only. Relative link targets remain valid when the common datasets parent is mounted
as one tree at a different location inside a container.

### Configuration

`split_ratios` controls overall train/val/test sizes. `primary_dimension` controls the
hard per-group quotas; keep it as `organ` for the intended multi-organ experiment.
Weights under `secondary_dimensions` control how strongly center, scanner, source,
and acceleration distributions are preserved. `seed` and `search_trials` control the
deterministic assignment search.

Every accepted patient must contain `kdata_full.mat`, `coilmap.mat`, `segmask.mat`, and
at least one matched `kdata_ktGaussianXX.mat`/`usmask_ktGaussianXX.mat` pair. The
expected source and total patient counts intentionally fail fast if the local dataset
changes. Set `invalid_case_policy` to `skip` only when intentionally building from an
incomplete source copy.

The original ValidationSet cases currently contain one acceleration pair per patient,
while TestSet_ALL and the prepared TrainSet contain all five factors
`10/20/30/40/50`. The split therefore balances `acceleration_profile`. The raw MAT
manifest path can use all cases and skips unavailable factors. The current windowed-HDF5
converter requires every configured acceleration, so either convert only complete
five-factor cases or extend that converter before using this mixed split with the
windowed backend. The split script never creates missing undersampled data or masks.

## Config

The 4D Flow config is:

```text
configs/nv_raw2insights_mri_base_4dflow.json
```

Important fields:

```json
{
  "data_path_train": [
    "/data/CMRx4DFlow2026-ChallengeData/R1R2/TaskR1R2/ValidationSet/Aorta/"
  ],
  "data_path_val": [
    "/data/CMRx4DFlow2026-ChallengeData/R1R2/TaskR1R2/ValidationSet/Aorta/"
  ],
  "is_4dflow_aorta": true,
  "use_external_csm": true,
  "train_mask_types": ["fixed"],
  "val_mask_types": ["fixed"],
  "four_dflow_accelerations": [10, 20, 30, 40, 50],
  "four_dflow_encodings": [0, 1, 2, 3]
}
```

Currently `data_path_train` and `data_path_val` point to the same dataset. This is useful for pipeline testing, but it is not an independent validation split.

## Training

### Multi-GPU Training

Example: use physical GPUs 1 and 3.

```bash
WANDB_MODE=offline CUDA_VISIBLE_DEVICES=1,3 torchrun --nproc_per_node=2 scripts/train.py \
  --config configs/nv_raw2insights_mri_base_4dflow.json
```

Inside PyTorch, these visible GPUs are remapped to:

```text
cuda:0 -> physical GPU 1
cuda:1 -> physical GPU 3
```

### Disable W&B Completely

If you do not want W&B at all:

```bash
WANDB_DISABLED=true CUDA_VISIBLE_DEVICES=1,3 torchrun --nproc_per_node=2 scripts/train.py \
  --config configs/nv_raw2insights_mri_base_4dflow.json
```

### Single-GPU Training

Set `"ddp": false` in the config, then run:

```bash
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python scripts/train.py \
  --config configs/nv_raw2insights_mri_base_4dflow.json
```

## Coilmap Check

Use this script to verify whether `coilmap.mat` produces a reasonable coil-combined image.

```bash
python scripts/check_4dflow_coilmap_combine.py \
  --patient-dir "/data/CMRx4DFlow2026-ChallengeData/R1R2/TaskR1R2/ValidationSet/Aorta/Center007/GE_30T_Architect/P076/" \
  --enc 0 \
  --frame 0
```

By default, the PNG is saved to the workspace-local folder:

```text
outputs/coilmap_checks/
```

Example output name:

```text
outputs/coilmap_checks/P076_coilmap_check_enc0_t0_x64.png
```

The script does not modify the `.mat` files.

## Optional: Generate 4D Flow JSON Manifests Manually

Training can generate manifests automatically inside the experiment folder. If you want to generate them manually:

```bash
python scripts/create_4dflow_aorta_json.py \
  --root "/data/CMRx4DFlow2026-ChallengeData/R1R2/TaskR1R2/ValidationSet/Aorta/" \
  --out "outputs/4dflow_jsons"
```

Each generated JSON contains:

```json
{
  "kspace": "path/to/kdata_ktGaussian10.mat",
  "target_kspace": "path/to/kdata_full.mat",
  "mask": ["path/to/usmask_ktGaussian10.mat"],
  "mask_type": "ktGaussian10",
  "acquisition": "Flow2d",
  "encoding_idx": 0,
  "is_4dflow": true,
  "coilmap": "path/to/coilmap.mat"
}
```

## Submission Export and Evaluation

`scripts/run_4dflow_inference.py` sensitivity-combines multi-coil complex output by default, so its organized
`final` tree is directly exportable. Use `--preserve-multicoil-output` only when coil-resolved output is needed for
debugging. Existing coil-resolved runs must first be converted with `scripts/tools/fix_4dflow_recon_coil_dim.py`.

Export the per-encoding complex `.mat` reconstructions to the official sparse NPZ submission tree with:

```bash
python scripts/tools/export_4dflow_submission.py \
  --recon-root "/path/to/inference/R1R2/final/Aorta" \
  --data-root "/path/to/ChallengeData/TaskR1&R2/ValidationSet/Aorta" \
  --out-root "/path/to/inference/R1R2/submission" \
  --task TaskR1R2 \
  --split ValidationSet \
  --anatomy Aorta \
  --recon-layout yzxt \
  --overwrite
```

The exporter expects one complex reconstruction per encoding and acceleration. It supports either flat inference files:

```text
Center007__GE_30T_Architect__P076__ktGaussian10__enc0.mat
```

or organized files:

```text
Center007/GE_30T_Architect/P076/kdata_ktGaussian10_enc0_recon.mat
```

It writes:

```text
TaskR1R2/ValidationSet/Aorta/Center007/GE_30T_Architect/P076/img_ktGaussian10.npz
```

The output is multiplied by the official `segmask.mat`, matching the challenge sparse-submission format. By default the result is a directory tree, not a zip file. Add `--zip` only if a `Submission.zip` archive is needed.

For TaskS2, run the exporter once per anatomy folder, changing `--recon-root`, `--data-root`, and `--anatomy` accordingly.

Evaluate an exported validation submission against local GT with:

```bash
python scripts/tools/evaluate_4dflow_submission.py \
  --submission-root "/path/to/inference/R1R2/submission" \
  --gt-root "/mnt/nas/nas3/openData/rawdata/4dFlow/ChallengeData_GT" \
  --eval-code-dir "/mnt/nas/nas3/openData/rawdata/4dFlow/ChallengeData_GT/EvaluationCode" \
  --out-csv "/path/to/inference/R1R2/submission/eval_metrics.csv" \
  --out-json "/path/to/inference/R1R2/submission/eval_summary.json" \
  --task TaskR1R2 \
  --include-complex-diff \
  --skip-errors
```

`--gt-root` should point to the directory that contains the task folders, for example `TaskR1R2/ValidationSet/Aorta/...`. The evaluator records per-case metrics in the CSV and summary means in the JSON.

## Modified / Added Scripts

### `scripts/readers.py`

Modified `CMRxReconReader` to support 4D Flow Aorta JSON files.

For 4D Flow data, it reads:

```text
kdata_ktGaussianXX.mat  -> undersampled input
kdata_full.mat          -> fully sampled GT
usmask_ktGaussianXX.mat -> fixed mask condition
coilmap.mat             -> external coil sensitivity maps
```

It does not generate masks from full k-space.

### `scripts/transforms.py`

Added 4D Flow conversion utilities:

```text
raw_4dflow_to_hybrid()
raw_4dflow_mask_to_hybrid()
raw_4dflow_coilmap_to_hybrid()
```

The fixed-mask branch now uses the already undersampled k-space as input and the full k-space as target.

The coilmap is converted into the same layout as the model input and passed forward as `sensitivity_maps`.

### `scripts/models/restormer/restormer.py`

Modified the Restormer MRI model to support external coil sensitivity maps.

When:

```json
"use_external_csm": true
```

the model uses `coilmap.mat` from the patient folder instead of estimating coil maps internally.

The coil sensitivity model module is kept in the architecture for pretrained weight compatibility, but its parameters are frozen when external coil maps are used.

### `scripts/models/latent_recon.py`

Modified the flow wrapper so `sensitivity_maps` can be passed through the cascade/flow model.

### `scripts/train.py`

Modified training to support `is_4dflow_aorta`.

When enabled, training scans:

```text
Center*/Scanner*/Patient*/
```

and automatically creates JSON manifests under the experiment output folder:

```text
<exp_dir>/<exp>/jsons_train/
<exp_dir>/<exp>/jsons_val/
```

It also passes external coil maps into the model during training and validation.

### `scripts/train_utils.py`

Disabled incompatible CMRxRecon k-space augmentation for 4D Flow Aorta training.

### `scripts/check_4dflow_coilmap_combine.py`

New utility script for visually checking whether `coilmap.mat` works for SENSE-style coil combination.

Default output:

```text
outputs/coilmap_checks/
```

### `scripts/create_4dflow_aorta_json.py`

New utility script to manually generate JSON manifests for 4D Flow Aorta data.

### `scripts/path_safety.py`

New helper that can prevent accidental writes into raw challenge data directories.

It is intended to prevent writing outputs under paths that look like:

```text
ChallengeData
ValidationSet
TrainingSet
Aorta
```

### `scripts/run_4dflow_inference.py`

Utility script for running inference over 4D Flow Aorta cases and organizing results.

It creates temporary JSON inputs, runs `scripts/inference.py`, sensitivity-combines multi-coil output, then copies
exporter-ready complex reconstructions into an organized output folder. Pass `--preserve-multicoil-output` to retain
the legacy coil-resolved output instead.

### `scripts/tools/fix_4dflow_recon_coil_dim.py`

Legacy utility for sensitivity-combining coil-resolved complex `.mat` files created by older inference runs or by
`run_4dflow_inference.py --preserve-multicoil-output`.

### `scripts/reorganize_4dflow_outputs.py`

Utility script for reorganizing flat inference outputs into:

```text
Center/Scanner/Patient/
```

### `scripts/tools/export_4dflow_submission.py`

Utility script for converting complex 4D Flow inference `.mat` files into the official CMRx4DFlow sparse NPZ submission format.

### `scripts/tools/evaluate_4dflow_submission.py`

Utility script for computing validation metrics from an exported submission tree using the official EvaluationCode utilities.

### `scripts/visualize_4dflow_gt_img4ranking.py`

Utility script for visualizing full 4D Flow GT k-space in an img4ranking-like style.

### `scripts/vis_tools/`

Additional visualization and evaluation helpers:

```text
save_kspace_frames.py
save_recon_frames.py
show_zf_gt_recon_grid.py
evaluate_case.py
```

These are optional debugging tools and are not required for training.

## Notes

- The original pretrained model weights can still be loaded because the model input shape is kept compatible.
- `enc` is split into the sample dimension instead of changing the model architecture.
- The model uses existing `coilmap.mat` instead of estimating coil maps.
- The fixed masks are read from `usmask_ktGaussianXX.mat`.
- The undersampled inputs are read directly from `kdata_ktGaussianXX.mat`.
- The training target is always `kdata_full.mat`.
