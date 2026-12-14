# 如何复核与复现

## 只检查公开结果

在仓库根目录运行以下命令。只用 Python 3.11 标准库即可检查所有方法的加权统计、配对差值、原机文件哈希与文档链接，并重画两幅图。

```bash
python3 -B -m unittest discover -s tests -v
python3 scripts/charts.py
```

这一步用公开的五套分项均值核对合计。若要从逐帧数组重算，请在拥有数据访问权限的环境中按[路径索引](paths.md)查找原始产物。对开发机上的 262 个文件做完整校验可运行 `python3 scripts/verify_manifest.py`。

## 仅复核相机

准备五个数据集各自的 `<数据集>/humandata.npz`。安装 NumPy 后运行以下命令，结果应与[存档](../results/camera/metrics.json)一致。此项不依赖 GPU 和人体模型。

```bash
python3 -B scripts/check.py /path/to/EgoSMPLX_annotations > camera_metrics.json
```

[相机核查](camera.md)中另有对部分原始图像、原始逐帧文件和外参拟合的抽检记录。该命令只验证已给定的投影、双目相对位姿及旋转矩阵。

## 从训练标注重新拟合

实验环境为 Linux、Python 3.11、A100 80 GB、PyTorch 2.9.1+cu129 和 NumPy 2.4.2，关闭 TF32。共享 β 时单个数据集一次性在 GPU 上联合求解。显存需求与记录数有关，未验证小显存设备。使用受信任的标注和模型，部分 NPZ 含有 Python 对象，需要启用 pickle 读取。

1. 在独立环境中安装和驱动兼容的 CUDA 版 PyTorch，随后安装 [Python 依赖](../requirements.txt)。上游使用自带的 SMPL-X 实现。
2. 准备[上游源码](https://github.com/naso06/EgoSMPLX/tree/61f624ffbd4c18cd8b4a193a00fc9dca81c69a19)的指定提交，需包含 `human_body_prior/` 和 `common/utils/smplx/smplx/`。获取模型和数据需遵守各自的许可。VPoser 目录须含 `V02_05.yaml` 与 `snapshots/vp.ckpt`。原实验输入哈希参见[文件清单](../provenance/files.csv)。
3. 选择一个尚不存在的输出目录。在仓库根目录执行以下命令。最后一个参数的父目录须已存在。

```bash
python -m pip install -r requirements.txt
git clone https://github.com/naso06/EgoSMPLX.git /path/to/upstream
git -C /path/to/upstream checkout 61f624ffbd4c18cd8b4a193a00fc9dca81c69a19
bash reproduce.sh /path/to/EgoSMPLX_annotations \
  /path/to/SMPLX_NEUTRAL.npz /path/to/vp /path/to/upstream /path/to/new-run
```

在开发机已有相同输入时，直接使用以下命令，跳过下载上游代码的步骤。输出目录只创建一次。

```bash
F=/project/fileset/xts0007/260802038/fit_audit_20261214
bash reproduce.sh "$F/EgoSMPLX_annotations" "$F/SMPLX_NEUTRAL.npz" \
  "$F/vp" "$F/EgoSMPLX" "$F/../smplx-study-new-run"
```

脚本在输出目录内建立输入的符号链接，原始标注保持只读。输出目录含私人数据和模型链接，请勿直接发布。完整流程针对此次固定五套数据编写，包含记录数和分组检查。更换数据时需同步调整分组、关节映射和校验条件。

|阶段|主要脚本|检查内容或输出|
|---|---|---|
|原参数还原|[baseline.py](../scripts/baseline.py)|原始关节、掩码、相机与双髋 MPJPE、PA-MPJPE|
|逐帧拟合|[fit.py](../scripts/fit.py)、[verify.py](../scripts/verify.py)、[report.py](../scripts/report.py)|32,768 条一批，完整模型回算，输出 `summary.csv` 和 `verification.json`|
|固定体型对照|[shape_control.py](../scripts/shape_control.py)|每套取 1,024 条，原形状及零形状分别固定|
|共享体型|[分组与求解](../scripts/shared_temporal/)|按人共享 β，按连续性分轨，检查时序权重 0 和 0.20|
|时序与 2D|[求解与评估](../scripts/weight_sweep/)|补充 6 组权重，核查鱼眼查表误差，按所有方法收集像素和运动指标|
|总表|[aggregate.py](../scripts/weight_sweep/aggregate.py)|`weight_sweep/summary.csv`、`diagnostics.csv`、`paired_deltas.csv` 和 `checks.json`|

### 读数与精度

- 3D 误差按记录等权。双髋 MPJPE 先减去每帧双髋中点。PA-MPJPE 允许平移、旋转和统一正比例缩放，禁止镜像。像素误差按有效点数加权。速度和二阶指标按有效连续三帧组加权。
- 分数使用未舍入数据计算。不同设备或软件版本下 GPU 优化存在数值差异，重跑请比较指标及前向误差。文件哈希用于核对存档原件。
- 开发机实验曾调用上游 `rigid_align` 做交叉验证。公开脚本以[独立单样本实现](../scripts/repo_alignment.py)核对批量 PA，无需复制上游函数。公开版也统一了配置路径、导入和控制实验入口。

### 发布前复核范围

使用原机中间数组重新生成了 522,248 条记录的基线汇总、十组汇总、诊断、配对差值与人物统计，和原件逐字节一致。五套相机统计及可微投影检查通过。另用 SceneEgo 前 32 条记录完成 300 步逐帧、共享时序 0.20、0.02 以及 0.02 加 2D 0.05 的 GPU 运行和评分检查。未用整理后的入口从头重跑全量拟合。
