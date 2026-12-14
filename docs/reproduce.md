# 如何复核与复现

## 只检查公开结果

在仓库根目录运行以下命令。只用 Python 3.11 标准库即可检查所有方法的加权统计、配对差值、公开结果与清单的哈希对应关系及文档链接，并重画六幅 SVG 图。

```bash
python3 -B -m unittest discover -s tests -v
python3 scripts/charts.py
python3 scripts/study_figures.py
```

首页四张图由[绘图脚本](../scripts/study_figures.py)读取汇总表生成。另需导出两倍分辨率 PNG 和单页 PDF 时，请在安装了 Cairo 和中文字体的环境运行以下命令。已发布的版本使用 macOS 的 Heiti SC 和 Arial。其他系统如遇缺字，可将绘图脚本的 `FONT` 首选字体改为当地已安装的中文字体，再检查导出结果。

```bash
python3 -m pip install cairosvg==2.8.2
python3 scripts/study_figures.py --export
```

这一步用公开的五套分项均值核对合计。若要从逐帧数组重算，请在拥有数据访问权限的环境中按[路径索引](paths.md)查找原始产物。对开发机上的三份文件清单做完整校验可运行 `python3 scripts/verify_manifest.py`。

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

### 首轮发布前复核范围

使用原机中间数组重新生成了 522,248 条记录的基线汇总、十组汇总、诊断、配对差值与人物统计，和原件逐字节一致。五套相机统计及可微投影检查通过。另用 SceneEgo 前 32 条记录完成 300 步逐帧、共享时序 0.20、0.02 以及 0.02 加 2D 0.05 的 GPU 运行和评分检查。未用整理后的入口从头重跑全量拟合。

## 复现默认 IK 和逐项对照

[补充入口](../reproduce_ik.sh)复用上面生成的实验目录。也可直接使用原开发机的输入和已有 E 组结果。运行环境与首轮相同。首次获取上游源码时请固定到本页指定提交。

```bash
F=/project/fileset/xts0007/260802038/fit_audit_20261214
export PYTHONPATH="$F/lib${PYTHONPATH:+:$PYTHONPATH}"
bash reproduce_ik.sh "$F" "$F/EgoSMPLX" "$F/../ik-new-run"
```

第一参数为包含 `inputs`、`scores`、`shared_temporal` 和 `weight_sweep/targets` 的基线目录，第二参数为上游源码目录，第三参数为尚不存在的输出目录。入口按顺序运行以下脚本。

1. [compare_ik.py](../scripts/compare_ik.py) 运行 A16、A10、B、C、D。全量沿用相同数据集顺序和批次切分。传入阶段名可以单独运行指定组。
2. [validate_ik.py](../scripts/validate_ik.py) 逐条用完整 SMPL-X 回算，检查关节与 PA 的数值差。发布运行时使用 `--wait 300` 允许与拟合并行，顺序执行可省略等待。
3. [ik_batch_check.py](../scripts/ik_batch_check.py) 在每套数据上按随机种子 20261214 抽同样的 5 条记录做批大小检查。
4. [ik_diagnostics.py](../scripts/ik_diagnostics.py) 复核相机坐标下的质心偏差、2D 和运动指标。
5. [aggregate_ik.py](../scripts/aggregate_ik.py) 读入原训练参数和逐帧 E 组已有得分，重算[逐阶段统计](../results/ik/summary.csv)和[配对变化](../results/ik/paired.csv)。

以上脚本只读取链接指向的基线文件。新增结果位于输出目录中的 `ik/`。只有五组新增配置执行了全量优化，E 与 train 沿用首轮全量回算。

## 复现骨长与分层 IK

[本轮入口](../experiments/bone_ik/reproduce.sh)使用首轮的逐帧 E、共享体型 T00 和分组文件，无需先运行默认 IK 对照。可用首轮新建的输出目录替换第一参数，第二参数仍指向指定版本的上游源码，第三参数为尚不存在的新目录。

```bash
F=/project/fileset/xts0007/260802038/fit_audit_20261214
bash experiments/bone_ik/reproduce.sh "$F" "$F/EgoSMPLX" "$F/../bone-ik-new-run"
```

1. 检查每套数据的 `inputs`、`scores` 和 `shared_temporal` 产物，包括 `temporal/*_scores.npz`。最后一类文件提供 E 的运动分数。分层求解本身没有时序损失。
2. [求解器](../scripts/bone_ik.py)分别生成 bone、no_bone、flat、tight 和 guard 五套参数。[算法说明](methodology.md)列出了体型目标、分层步骤和拟合输入。
3. [验证脚本](../scripts/bone_validate.py)用完整 SMPL-X 逐行回算。随后[汇总脚本](../scripts/bone_report.py)写入 `report/` 下的三个文件，可与[公开结果](../results/bone_ik/)比较。

发布时复核了三份清单内的原机文件、公开汇总和图表。此次发布沿用已完成的全量拟合，没有从零重跑三轮优化。
