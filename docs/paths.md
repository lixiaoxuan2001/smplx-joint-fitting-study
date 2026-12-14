# 开发机文件与行号索引

2026-12-14 至 15 日，在资源区 5 保存了三轮实验快照，共 493 个文件。[骨长与分层 IK 清单](../provenance/bone_ik_files.csv)收录 71 个文件。[新增 IK 文件清单](../provenance/ik_files.csv)收录默认 IK 和逐项对照的 160 个文件。首轮[文件清单](../provenance/files.csv)逐项记录 **262 个文件的绝对路径、字节数、SHA-256**。清单便于有访问权限的成员查找原件，路径不提供访问权限。它覆盖实验输入、脚本、日志和产物，跳过缓存、下载工具及依赖库。目录如迁移，可通过哈希匹配原件。

|下文简称|开发机绝对目录|
|---|---|
|F| `/project/fileset/xts0007/260802038/fit_audit_20261214` |
|I| `/project/fileset/xts0007/260802038/ik_comparison_20261214` |
|H| `/project/fileset/xts0007/260802038/bone_hier_20261215` |
|C| `/project/fileset/xts0007/260802038/camera_audit_20261214` |

`D` 取 `EgoPW`、`SceneEgo`、`EgoWholeBody`、`UnrealEgo-RW`、`EgoFishBody` 之一。表中 `F/`、`I/`、`H/` 和 `C/` 分别替换为上表目录。

## 骨长与分层 IK

`M` 取 `bone`、`no_bone`、`flat`、`tight` 或 `guard`。主方案是 `bone`。原始行号从 0 开始，不按拟合批次拆分文件。

|查找内容|开发机路径与字段|
|---|---|
|初值及分组| `F/shared_temporal/shared/D.npz` 中的 T00 和 `F/shared_temporal/D_index.npz` 中的 `pid` |
|拟合参数| `H/M/D.npz` 中的 `pose_body`、`root_orient`、`trans`、`betas`、`pred` 及相对 T00 的旋转变化 `rot_delta`。位置单位为米，角度单位为弧度 |
|按组查体型与目标骨长| 同一文件内按 `pid[i]` 查 `shared_beta` 和 `target_lengths_mm`。前者与第 i 行的 `betas` 逐元素相同 |
|误差与检查| `H/M/D_scores.npz` 中 `s` 三列依次为相机、双髋和 PA 误差，单位为 mm。另有三帧运动指标 `mo`、骨长绝对误差 `bone_err` 和检查记录 `checks` |
|汇总统计| `H/report/summary.csv`、`H/report/groups.csv`、`H/report/checks.json`，与[公开结果](../results/bone_ik/)逐字节对应 |
|求解、复核与日志| `H/experiments/bone_ik/reproduce.sh`、`H/scripts/bone_ik.py`、`H/scripts/bone_validate.py`、`H/scripts/bone_report.py`、`H/M.log`、`H/validate.log`、`H/guard_check.log` |

例如，主方案的 EgoPW 第 121920 行使用 `H/bone/EgoPW.npz` 和 `H/bone/EgoPW_scores.npz` 的第 121920 行。运动指标另按连续三帧编号，见下文的分组索引。

## 新增的默认 IK 对照

- `I/scripts/compare_ik.py` 调用上游引擎。上游源文件及模型与首轮相同，见下表。新增实验目录的 `inputs`、`scores`、`vp`、`SMPLX_NEUTRAL.npz`、`shared_temporal`、`weight_sweep` 都指向首轮目录。
- `I/ik/<阶段>/D_起始行号.npz` 保存逐帧参数。阶段取 `A16`、`A10`、`B`、`C` 或 `D`，末尾的起始行号仍按 32,768 条一批、6 位数字编号。例如原始默认配置的 EgoPW 第 121920 行对应 `I/ik/A16/EgoPW_098304.npz` 的第 23616 行。
- `I/ik/<阶段>/D_scores.npz` 保存完整模型回算分数。`s` 按原行序排列，依次是相机、双髋、PA 三列。`steps` 按批次记录迭代次数。对照组 train 和 E 直接从 `F/scores/D.npz` 的第 0–2 和 3–5 列读取。
- `I/ik/` 内有 `summary.csv`、`paired.csv`、`checks.json`、`batch_check.csv` 及 `diagnostics.csv`。日志在 `I/` 下。见[实验说明](ik.md)及[公开汇总](../results/ik/)。

## 输入、代码和汇总

|查找内容|开发机路径|
|---|---|
|原训练参数、关节、掩码、序列元数据| `F/EgoSMPLX_annotations/D/humandata.npz` |
|模型和先验| `F/SMPLX_NEUTRAL.npz`、`F/vp/V02_05.yaml`、`F/vp/snapshots/vp.ckpt` |
|上游模块| `F/EgoSMPLX/human_body_prior/models/ik_engine.py`、`F/EgoSMPLX/common/utils/smplx/smplx/` |
|逐帧拟合与验证| `F/baseline.py`、`F/fit.py`、`F/verify.py`、`F/report.py`、`F/summary.csv`、`F/verification.json`、`F/fit_diagnostics.json` |
|控制实验及迭代轨迹| `F/shape_control.py`、`F/shape_control.json`、`F/explain_ik.py`、`F/explanation.json` |
|分组与早期时序实验| `F/shared_temporal/grouping.py`、`F/shared_temporal/solve.py`、`F/shared_temporal/validate.py`、`F/shared_temporal/summary.csv`、`F/shared_temporal/motion.csv`、`F/shared_temporal/shape_check.json` |
|权重与重投影实验| `F/weight_sweep/reproduce.sh`、`F/weight_sweep/solve_time.py`、`F/weight_sweep/solve_uv.py`、`F/weight_sweep/aggregate.py` |
|十组结果及检查| `F/weight_sweep/` 下的 `summary.csv`、`paired_deltas.csv`、`diagnostics.csv`、`by_subject.csv`、`audit.json`、`checks.json` |
|相机核查与参数| `C/check.py`、`C/metrics.json`、`C/annotation_projection.json`、`C/stereo_by_date.json`、`C/check_egopw_centers.py`、`C/egofishbody_out_of_fov.csv` |

## 由方法名定位到逐帧参数

|方法名|含义|开发机文件|
|---|---|---|
|train|原训练参数| `F/EgoSMPLX_annotations/D/humandata.npz` 中的 `smplx`，还原关节见 `F/inputs/D.npz` 的 `pred` |
|free|自由逐帧| `F/fits/D_起始行号.npz`，批长 32,768，文件名末尾为 6 位十进制数 |
|t00|仅共享 β| `F/shared_temporal/shared/D.npz` |
|t20|共享 β，时序 0.20| `F/shared_temporal/temporal/D.npz` |
|t02、t05、t10|时序 0.02、0.05、0.10| `F/weight_sweep/方法名/D.npz` |
|t02uv05、t05uv05、t05uv20|在对应时序设置下增加 2D 约束，后两位除以 100 为权重| `F/weight_sweep/方法名/D.npz` |

- 所有样本行号从 0 开始。逐帧批次的起始行号为 `(i // 32768) * 32768`，批内行号为 `i % 32768`。共享拟合按原 NPZ 行序保存 `root_orient`、`pose_body`、`trans`、`betas`、`pred` 等。位置以米为单位。
- `F/shared_temporal/D_index.npz` 含人物编号 `pid`、轨迹编号 `tid`、帧号 `frame`、排序索引 `perm` 及连续三帧中心 `center`。用 `shared_beta[pid[i]]` 查第 i 行的体型。
- `F/scores/D.npz` 的 `s` 可重排为 `(-1, 2, 3, 3)`，依次对应记录、共同或原生关节、三组比较、三种指标。比较顺序为原参数对标注点、逐帧重拟合对标注点、逐帧重拟合对原参数。指标顺序为相机、双髋、PA。
- 共享拟合的 `D_scores.npz` 与 `D.npz` 同目录。2D 目标在 `F/weight_sweep/targets/D.npz`。十种方法的统一评价在 `F/weight_sweep/eval/方法名_D.npz`。`s` 三列同上，`px_sum` 和 `px_count` 是行内像素误差和与有效点数。运动指标 `mo` 按三帧组存放，中心对应原始行 `perm[center]`。
- 例如查 EgoPW 第 121920 行的自由逐帧结果，应读取 `F/fits/EgoPW_098304.npz` 的第 23616 行。对照时序 0.02 的结果，则读 `F/weight_sweep/t02/EgoPW.npz` 第 121920 行，再从 `F/weight_sweep/eval/t02_EgoPW.npz` 的同一行查误差。

## 核验方法

在可访问原目录的开发机上，从本仓库根目录运行以下命令，只读取清单所列文件。

```bash
python scripts/verify_manifest.py
```

[复现脚本](../reproduce.sh)是为新目录整理的版本，路径和导入方式与原机脚本有所不同。哈希指向开发机原件。
