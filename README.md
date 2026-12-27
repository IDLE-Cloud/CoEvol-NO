# CoEvol-NO: 基于预测-校正机制的多演算神经算子

> **注意**: 本仓库代码由 AI 辅助重构，细节待人工检查确认。

**[English](README_EN.md)** | 中文

**CoEvol-NO** (ICML 2026) 官方实现。

## 概述

CoEvol-NO 提出了一种多演算（Co-Evolution）框架用于神经算子。核心思想是：维护一组可学习的隐状态 S 和网格序列 X，通过预测-校正（Predictor-Corrector, PC）机制进行双向演化更新，实现线性复杂度 O(NMC)，其中 M << N。

### 三种演化范式

| 范式 | 模型类 | 描述 |
|------|--------|------|
| **Co-Evolution** | `CoEvolNO` | S 和 X 双向 PC 更新（完整模型） |
| **State-Evol** | `CoEvolNOLatent` | 编码 → 演化 → 解码（仅隐状态演化） |
| **Coords-Evol** | `CoEvolNOSequence` | 每层独立局部隐状态（无跨层共享状态） |

### 核心特性

- 预测-校正（PC）机制：默认通过解析公式计算 S 的完整梯度，也可切换为 autograd
- 动量 + LayerScale：稳定深层演化训练
- 线性复杂度注意力：O(NMC)，M << N
- 同时支持结构化网格和非结构化网格输入
- Branch 算子网络封装，用于 PDE 任务

### 预测-校正（PC）更新规则

```
预测器:   S_pred = CrossAttn(Q=S, K=X, V=X)
校正损失: L_S = -<S, S_pred>  (点积)  或  ||S - S_pred||² / 2  (L2)
设 J = ∂S_pred / ∂S
点积梯度: ∇_S L_S = -S_pred - J^T S
L2 梯度:  ∇_S L_S = (S - S_pred) - J^T (S - S_pred)
一阶近似: 省略上式中含 J 的项
动量更新: m_t = β · m_{t-1} + ∇_S L_S
状态更新: S_t = S_{t-1} - η · m_t
```

### 消融变体

通过 `x_exact_update` 和 `s_approximate` 控制四种配置：

| 变体 | S 更新方式 | X 更新方式 | 说明 |
|------|-----------|-----------|------|
| `dual_exact` | 精确梯度 | 精确梯度 | 完整模型 |
| `s_exact` | 精确梯度 | 一阶近似 | 默认 CoEvol-NO |
| `x_exact` | 一阶近似 | 精确梯度 | 消融实验 |
| `first_order` | 一阶近似 | 一阶近似 | 消融实验 |

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

### PDE 标准基准实验

```bash
# Darcy Flow（达西流）
bash scripts/run_darcy.sh /path/to/AI4PDE 0

# Navier-Stokes（纳维-斯托克斯方程）
bash scripts/run_ns.sh /path/to/NavierStokes_V1e-5_N1200_T20.mat 0

# Elasticity（弹性力学）
bash scripts/run_elasticity.sh /path/to/AI4PDE 0

# Pipe Flow（管道流）
bash scripts/run_pipe.sh /path/to/AI4PDE/pipe 0

# Airfoil（翼型绕流，PDE 基准）
bash scripts/run_airfoil.sh /path/to/AI4PDE/airfoil/naca 0
```

Darcy 目录须直接包含两个 `piececonst_r421_N1024_smooth*.mat`，按步长 5 将 421×421 采样为 85×85。输入 `coeff` 使用 float32，标签 `sol` 保留 MAT 中的浮点精度。Elasticity 目录下须包含 `elasticity/Meshes`。`run_airfoil.sh` 读取 `NACA_Cylinder_{X,Y,Q}.npy`；工业翼型 AirfRANS 使用下方的独立入口。

### PDE 默认配置与复现口径

各脚本和 `python -m tasks.pde_benchmarks.run --config configs/pde/<任务>.yaml --data_path <路径>` 使用同一份配置。以下为复现实验选用的 `s_exact` 设置；[旧版配置](https://github.com/IDLE-Cloud/CoEvol-NO/tree/cf5903b/configs/pde) 可按提交查询。

| 配置 | Batch | Seed | QKV 偏置 | 输出头前 LayerNorm | DropPath 上限 | 梯度裁剪 |
|---|---:|---:|---|---|---:|---:|
| [Elasticity](configs/pde/elasticity.yaml) | 1 | 0 | 开 | 关 | 0.1 | 无 |
| [NACA Airfoil](configs/pde/airfoil.yaml) | 4 | 0 | 开 | 开 | 0.1 | 0.1 |
| [Pipe](configs/pde/pipe.yaml) | 8 | 42 | 开 | 关 | 0.1 | 无 |
| [Darcy](configs/pde/darcy.yaml) | 4 | 0 | 开 | 开 | 0.2 | 无 |
| [Navier–Stokes](configs/pde/ns.yaml) | 2 | 0 | 关 | 关 | 0.1 | 无 |

静态任务的默认值来自单 seed 多配置复现；比较的是各配置 500 轮中最低的测试集相对 L2，不是独立验证集选模或多 seed 均值。Elasticity 用 H200，NACA 和 Darcy 用 H100，均为 PyTorch 2.7.1+cu128。Pipe 使用 H100、NVIDIA PyTorch 25.02 容器与 `training.matmul_precision: high`（允许 TF32）；其余任务的 CUDA 矩阵乘默认 `highest`。硬件、PyTorch 版本和计算精度会影响结果。NS 采用零噪声训练。

### 暂停、续训与复评

```bash
bash scripts/run_ns.sh /path/to/NavierStokes_V1e-5_N1200_T20.mat 0 --save_dir runs/ns --stop_after_epochs 1
bash scripts/run_ns.sh /path/to/NavierStokes_V1e-5_N1200_T20.mat 0 --save_dir runs/ns --resume_from runs/ns/ns.pt
bash scripts/run_ns.sh /path/to/NavierStokes_V1e-5_N1200_T20.mat 0 --save_dir runs/ns --resume_from runs/ns/ns_best.pt --eval
```

`<任务>.pt` 用于从最近一次保存的轮次续训，`<任务>_best.pt` 保存最早达到最低测试误差的权重（NS 按 `test_full_loss`，其余按 `rel_err`，不舍入）。复评末轮时把最后一条命令中的 `ns_best.pt` 换成训练完成的 `ns.pt`。`--eval` 不更新权重。续训需保持配置和数据路径一致；旧版只有权重的文件仅可复评。

每个配置/种子使用独立目录。`--stop_after_epochs` 不改变总学习率日程；`--smoke_batches 2` 仅做两个训练和测试批次，不写断点。JSONL 轮次从 1 计数；NS 训练回填真值，评测回填预测，`test_full_loss` 对每个样本整段求相对 L2 后平均，`test_step_loss` 是逐步平均。

### 工业任务

```bash
pip install -r requirements-industrial.txt
python -m tasks.airfoil_design.run --config configs/airfoil/paper.yaml --data_path /path/to/Dataset --task full
python -m tasks.car_design.run --config configs/car/default.yaml --data_path /path/to/training_data --fold_id 0
```

AirfRANS 用 `manifest.json` 与 `<case>/<case>_{internal.vtu,aerofoil.vtp}`，支持 `full/scarce/reynolds/aoa`。七维输入只含坐标、来流速度、距离和法向量；根据边界坐标确定表面，求解场 `U/p/nut` 仅作标签。仅训练集拟合标准化统计。论文规模配置为 398 轮、批量 1、宽度与 latent 数均为 128，原 `full.yaml` 保留不同设置。Car 支持 `param0` 至 `param8` 的原始 VTK，或已处理的 `train/*.pt` 和 `test/*.pt`（`x[N,7]`, `y[N,4]`, `surf[N]`，按输入单位评测）。用 `--save_path` 指定独立目录，`--resume_from <目录>/airfoil.pt` 或 `car.pt` 续训，加 `--eval` 仅复评。字段 MSE 与逐算例体积速度/表面压力相对 L2 是诊断量；不包含升阻力积分或 Spearman 评测。

### 模型 API

```python
from coevol_no import CoEvolNO, CoEvolNOLatent, CoEvolNOSequence, OperatorNet

# 主模型（结构化网格输入）
model = CoEvolNO(
    img_size=(64, 64), in_channels=1, coord_dim=2,
    depth=8, num_latents=128, dim_lat=128, dim_tok=128,
    num_heads=8, mlp_ratio=1.0, drop_path_rate=0.1,
)

# 非结构化网格输入（翼型、汽车等任务）
model = CoEvolNO(
    in_channels=0, coord_dim=7,  # Car 与 AirfRANS 都使用 7 通道输入
    depth=8, num_latents=32, dim_lat=256, dim_tok=256,
)

# 通过工厂类创建消融变体
from coevol_no.models import CoEvolNOVariant
model = CoEvolNOVariant.create('dual_exact', coord_dim=2, depth=8)

# Branch 封装（PDE 任务）
branch = CoEvolNO(in_channels=1, coord_dim=2, depth=8)
model = OperatorNet(branch=branch, num_basis=128, resolution=64)
```

## 解析梯度

CoEvol-NO 提供解析（analytical）版本的 PC 梯度计算，通过显式推导反向传播公式避免 `torch.autograd.grad(create_graph=True)` 的二阶图构建开销。

### S/X 解析梯度

```python
from coevol_no.analytical import (
    compute_s_gradient_analytical,
    compute_x_gradient_analytical,
)

# 替代 attn._compute_s_gradient() 的解析版本
grad_S, S_pred = compute_s_gradient_analytical(attn, x_lat, x_tok)

# 替代 attn._compute_x_gradient() 的解析版本
grad_X, X_pred = compute_x_gradient_analytical(attn, x_lat, x_tok, delta_S)
```

### PCFFN：Predictor-Corrector FFN

标准 FFN 的残差连接可替换为 PC 更新。通过 `use_pc_ffn=True` 启用，默认使用解析梯度（`analytical=True`）。

```python
from coevol_no import CoEvolNO

# 启用 PCFFN（默认使用解析梯度）
model = CoEvolNO(
    img_size=(64, 64), in_channels=1, depth=8,
    use_pc_ffn=True,              # 启用 PCFFN
    pc_ffn_loss_type='dot product', # PC 损失类型
    pc_ffn_momentum_beta=0.9,     # 动量系数
    pc_ffn_analytical=True,       # 使用解析梯度（默认）
)

# 也可单独使用 PCFFN
from coevol_no import PCFFN
pcffn = PCFFN(dim=128, hidden_dim=128, analytical=True)
x_out, momentum = pcffn(x, momentum)
```

### 等价性验证

```bash
python tests/test_analytical.py
python tests/test_pcffn.py
python -m pytest -q  # 需安装 pytest；工业任务测试还需 requirements-industrial.txt
```

### 速度基准

CPU 测试结果（B=4, N=1024, C=128）：

| 操作 | Autograd | 解析版本 | 加速比 |
|------|----------|----------|--------|
| S 梯度（精确） | 155ms | 51ms | **3.0x** |
| X 梯度（精确） | 228ms | 89ms | **2.6x** |
| PCFFN（精确） | 252ms | 174ms | **1.5x** |
| X 梯度（一阶近似） | 12ms | 13ms | ~1.0x |

```bash
python tests/benchmark_analytical.py
```

## 项目结构

```
CoEvol-NO/
├── coevol_no/              # 核心库
│   ├── models.py           # CoEvolNO, CoEvolNOLatent, CoEvolNOSequence
│   ├── attention.py        # DualExactStateAttention（核心 PC 模块）
│   ├── blocks.py           # DualExactBlock, PCFFN, LatentBlock, SequenceBlock
│   ├── layers.py           # LayerScale, Newton-Schulz 正交化
│   ├── analytical.py       # 解析梯度（S/X/FFN 的显式反向公式）
│   └── wrapper.py          # OperatorNet（Branch 封装）
├── baselines/              # 基线模型
│   ├── transolver/         # Transolver（2D 和非结构化网格版本）
│   ├── pc_transolver/      # PC-Transolver（Transolver + PC 机制）
│   └── operators/          # PerceiverIO, ISAB, ClusterAttention, LNO
├── utils/                  # 工具函数
│   ├── loss.py             # TestLoss（相对 Lp 误差）
│   ├── normalizer.py       # UnitTransformer, UnitGaussianNormalizer
│   └── visualization.py    # TensorVisualizer（PCA / 热力图）
├── tasks/                  # 任务训练代码
│   ├── pde_benchmarks/     # Darcy, NS, Elasticity, Airfoil, Pipe
│   ├── airfoil_design/     # AirfRANS 工业翼型设计任务
│   └── car_design/         # ShapeNetCar 工业汽车设计任务
├── configs/                # 每个任务的 YAML 配置文件
└── scripts/                # Shell 启动脚本
```

## 基线模型

包含以下基线模型用于对比实验：

| 基线 | 说明 |
|------|------|
| **Transolver** | Physics-Attention 切片注意力（2D + 非结构化网格） |
| **PC-Transolver** | Transolver + PC 机制（Attention/FFN 可独立切换 PC 更新） |
| **PerceiverIO** | 感知器 IO（可选交叉注意力） |
| **ISAB** | 集合 Transformer（Induced Set Attention） |
| **ClusterAttention** | LSH 聚类注意力 |
| **LNO** | 潜在神经算子（Latent Neural Operator） |

## 依赖

核心依赖：
- Python >= 3.8
- PyTorch >= 2.0
- einops, timm, numpy, scipy, h5py, tqdm, matplotlib, pyyaml, scikit-learn

工业任务额外依赖：
- `torch_geometric`（翼型、汽车任务）
- `pyvista` 和 VTK（AirfRANS 与原始 ShapeNetCar 数据加载）

## 引用

```bibtex
@inproceedings{coevolno2026,
  title={CoEvol-NO: Co-Evolution Neural Operator with Predictor-Corrector},
  author={},
  booktitle={International Conference on Machine Learning},
  year={2026}
}
```

## 致谢

Transolver 基线代码改编自 [Transolver](https://github.com/thuml/Transolver)。
