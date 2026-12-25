# MACE + ADQEq 的 ASE 计算器

本仓库用于 S3-R Split 模型的单点计算、长程能量与力分解和分子动力学。组合计算器将短程 MACE 的能量和力分别与 QEq 的能量和力相加。训练短程模型时，需先从参考能量和力中扣除同一套 QEq 的贡献。

## 从旧版迁移

当前版本只加载 `model.readout_layout = "split"` 的 S3-R 配置及其配套权重。原 ACSF 模型和共享主干权重无法直接使用。请准备以下文件，仓库不包含模型和结构数据。

- `mace.model` 是拟合 QEq 时冻结的特征模型。请核对原始权重，特征维度相同不足以保证结果一致。
- `qeq_mace_S3_best_config.json` 和 `qeq_mace_S3_best_params.msgpack` 来自同一个 Split 检查点。
- `interface.model` 是短程残差模型。仅计算 QEq 时无需加载它。

运行环境需包含 ASE、NumPy、PyTorch、mace-torch、e3nn、JAX、Flax、DMFF 和 freud-analysis。使用 L-BFGS 时还需安装 jaxopt。GPU 计算需要 PyTorch 和 JAX 都能访问相应设备。

## 单点计算和 MD

以下命令假定当前目录下有模型和周期结构文件，使用 Bash 数组复用参数。

```bash
common=(
  --structure STRU-2.pdb
  --qeq-mace-model mace.model
  --qeq-params qeq_mace_S3_best_params.msgpack
  --qeq-config qeq_mace_S3_best_config.json
  --total-charge 0
  --mace-device cuda
  --dipole-axis 2
)

python run_qeq_singlepoint.py "${common[@]}" --output qeq.extxyz
python run_singlepoint.py "${common[@]}" --mace-model interface.model --output combined.extxyz
python example_md.py "${common[@]}" --mace-model interface.model --steps 10 --trajectory md.extxyz
```

- 缺省时从 JSON 的 `features.model_path` 读取冻结模型路径，相对路径以 JSON 所在目录为基准。显式传入的路径以当前工作目录为基准。
- 界面体系默认沿 z 轴做偶极修正，法向为 y 时用 `--dipole-axis 1`。体相体系用 `--bulk` 关闭修正。三个命令均关闭电极电负性偏置。
- 默认 MACE 和读出网络使用 float32，QEq 求解使用 float64。使用 `--mace-dtype float64` 可切换到全双精度。CPU 运行可设置 `JAX_PLATFORM_NAME=cpu` 并传入 `--mace-device cpu`。
- 独立 QEq 计算输出 `qeq_energy`、`qeq_forces`、`qeq_charges`、`qeq_chi`、`qeq_hardness` 和 `qeq_eta`。能量、力和电荷单位分别为 eV、eV/Å 和 e。

## Python 接口

```python
from ase.io import read
from mace_adqeq import MACEJAXQEqCalculator

atoms = read("STRU-2.pdb")
atoms.info["total_charge"] = 0.0
atoms.calc = MACEJAXQEqCalculator(
    mace_model_path="interface.model",
    qeq_mace_model_path="mace.model",
    qeq_params_path="qeq_mace_S3_best_params.msgpack",
    qeq_config_path="qeq_mace_S3_best_config.json",
    mace_device="cuda",
    const_potential=False,
    qeq_options={"solver_mode": "hybrid", "pg_method": "cg", "dipole_axis": 2},
)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
charges = atoms.get_charges()
results = atoms.calc.results
```

总电荷依次取自 `atoms.info[total_charge_key]`、显式指定的 `default_total_charge` 和 JSON 中的 `qeq.total_charge`。三者均缺失时需指定总电荷。改变总电荷会触发重新计算。

| `results` 字段 | 含义 |
| --- | --- |
| `energy`、`free_energy`、`forces` | 组合能量和力，两个能量字段取值相同 |
| `short_range_energy`、`short_range_forces` | 短程 MACE 贡献 |
| `long_range_energy`、`long_range_forces` | QEq 贡献，力包含三个参数的坐标响应 |
| `charges`、`partial_charges` | 同一组平衡电荷 |
| `chi`、`hardness`、`eta` | 实际参与求解的逐原子参数 |
| `qeq_solver`、`qeq_pg_iterations`、`qeq_pg_error` | 当前求解器、投影迭代步数和残差 |

## 参数读出与电荷求解

1. `QEqParameterPredictor` 提取冻结 MACE 前两层的 256 维不变特征，使用训练集均值和标准差进行标准化。电负性 χ 使用独立主干，硬度 J 和高斯宽度 η 共用另一主干。每个主干有两层 64 单元的 SiLU 隐藏层，各输出均带线性跳连。
2. χ 的环境修正先取 `2 tanh(x)`，再减去帧内均值。元素偏置已并入导出的 χ 基线。J 和 η 分别将各自元素基线乘以 `exp(0.15 tanh(x))`，其中 x 为对应输出。
3. `JAXQEqModel` 在总电荷约束下求解 PME-QEq。Hybrid 首帧使用 KKT 矩阵法，后续以上一帧电荷热启动投影预条件共轭梯度法。迭代残差超出接受范围时回退到矩阵法。可用 `pg_method="lbfgs"` 切换迭代器。
4. 对独立构型可设 `solver_mode="matrix"`。更换轨迹或重新排列同种元素的原子时调用 `atoms.calc.reset_charge_state()`。求解器会自动检查元素序列和总电荷。
5. 直接调用底层求解器时，权重路径传给 `QEqParameterPredictor`，再将该对象传给 `model.calculate(atoms, predictor=predictor, total_charge=0.0)`。为获得完整响应力，请保留预测器的求导路径。单独传入三个参数数组时，求导将它们视为常量。

**恒电势设置**　组合计算器默认关闭电极偏置。直接构建底层 `JAXQEqModel` 时默认开启，提取无偏置标签请显式设置 `const_potential=False`。开启时，`const_potential.py` 在固定总电荷下对上下电极分别施加 χ 偏置。请通过 `qeq_options["potential_options"]` 指定电极轴、原子分组和偏置值，并核对电极识别结果。

## 测试

在已安装运行依赖的环境中，用 `JAX_PLATFORM_NAME=cpu python -m unittest discover -s tests -p test_s3r.py` 检查三参数读出与带电体系的投影求解。此测试无需模型文件。

真实 GPU 集成测试使用 `data/` 下的上述四个模型及配置文件，以及 288 原子的 `STRU-2.pdb`。运行 `python -m pytest -m cuda -s` 检查首帧矩阵求解、下一帧热启动、电荷守恒和能量与力的分解。
