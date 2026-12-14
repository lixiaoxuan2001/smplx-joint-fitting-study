# 五套训练标注的鱼眼投影与相机标定核查

2026-12-14，资源区 5。只读检查 `EgoSMPLX_annotations/<数据集>/humandata.npz` 和部分原始数据。没有改写标注。

## 结论

五套 2D 标注都能用对应的鱼眼模型复现，但不能共用同一个标定。最需要处理的是 EgoPW 主点差异、UnrealEgo-RW 双目外参随日期变化，以及 EgoFishBody 的 30 个视场外占位点。以下评估衡量数据内部的一致性。2D 与 3D 有同源生成的情况，误差极小不能证明实际物理标定的精度。

取 2D 和 3D 掩码都大于零的关节，按原图像素计算欧氏距离。共 522,248 个样本、8,362,100 对关节，含双目两侧样本和 EgoFishBody 的弱监督点。投影误差统计排除 30 个视场外占位点，保留超出图像矩形的正常投影。每套数据抽读一张原图核对尺寸。UnrealEgo-RW 为 872×872，其余为 1280×1024。

| 数据集 | 样本 | 掩码内点数 | 重投影 P95（px） | 超出原图矩形 |
|---|---:|---:|---:|---:|
| EgoPW | 133,100 | 1,996,500 | 0.000062 | 378 |
| SceneEgo | 14,838 | 192,894 | 0.000036 | 130 |
| EgoWholeBody | 50,012 | 700,168 | 0.000036 | 732 |
| UnrealEgo-RW | 219,576 | 2,854,488 | 0.000036 | 3,871 |
| EgoFishBody | 104,722 | 2,618,050 | 0.000072 | 44 |

## 内参与外参

- **EgoPW**。作者 [01_12 标定](https://github.com/jianwang-mpi/egowholemocap/blob/main/mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json)直接用于本批标注时中位误差 45.15 px。[05_08 标定](https://github.com/jianwang-mpi/SceneEgo/blob/main/utils/fisheye/fisheye.calibration_05_08.json)的径向多项式吻合，但需将输出平移 (+44.77657, +2.52101) px。以前 1,000 帧估计的等效主点为 (659.708739, 530.055664) px，未应用额外仿射项。其余 132,100 帧最大误差小于 0.0005 px。抽查 7 个原始 pseudo_gt.pkl，共匹配 19,900 帧，训练集 3D 与 optimized_local_pose 一致，2D 与 joints_2d 的最大差异小于 0.00014 px。缺少可独立核对的逐帧外参，不能由主点偏差推断相机安装错误。
- **SceneEgo**。使用 05_08 的主点和 polynomialW2C，无额外仿射。全量 13 个有效关节按 syn.json 同步后与五个序列的 ego_pose_gt 一致。先用 calib_board_pose 变换 ext_pose_gt，再按每个序列前 100 帧拟合固定的标定板到相机刚体变换，其余原始帧的 218,760 个关节最大残差小于 0.001 mm。2D 由 3D 投影生成。
- **EgoWholeBody**。使用 01_12 主点和 polynomialW2C，无额外仿射。50,012 个 camera_to_world 的旋转正交性与行列式最大偏差均小于 2e-7。均匀抽取 10 个动作、146 帧，逐帧与 ego_camera_info.pkl 对照。按列向量用 diag(1,-1,-1) Rᵀ (X_world − t) 将 joint_info.pkl 的 location 转至训练相机系，2,044 个关节最大差异小于 0.00021 mm。
- **UnrealEgo-RW**。按 camera_side 选左右 Scaramuzza 标定并应用 affine。使用 OpenCV 鱼眼文件时，图内且正深度点的左、右中位差分别为 2.05、1.70 px。按 source_sequence 和 frame_index 严格匹配 109,788 对。每个采集日用首个序列拟合左到右刚体变换，其余 493 个序列共 108,184 对的最大残差小于 0.00025 mm。全数据共用一个变换时，每十对取一对拟合，其余点中位残差 13.86 mm。五日各抽一帧比对原始 JSON，左右 2D 均一致，3D 从厘米转换到米后最大分量差小于 1e-7 m。这里验证的是左右相对位姿。
- **EgoFishBody**。采用标注中的 Blender 多项式，等效中心 (640,512) 和传感器宽 36 mm 从标注反推。清单 canonical_to_camera_matrix 与 inv(camera_matrix_world) @ object_matrix_world 相符。再应用 diag(1,-1,-1)，523 个片段的 104,722 个根关节与训练标注最大差异小于 0.00003 mm。该检查覆盖根关节位置，不能单独确定所有关节朝向。

## 训练注意事项

5,155 个点在原图矩形外。正掩码只表示有关节监督，计算 2D 损失前仍需检查原图及裁剪后的边界。EgoFishBody 另有 16 个样本共 30 个关节与光轴夹角超过 112.349°，坐标为 (0,0) 且 2D 权重为 1。应按视场角排除这些 2D 占位点，保留有效 3D。鱼眼视场可大于 180°，不要只按 z 的正负筛选。SceneEgo、EgoWholeBody、EgoFishBody 的 2D 第三通道为深度，不能当作置信度。

## 文件

[相机参数](../configs/camera/) · [统计结果](../results/camera/metrics.json) · [核查代码](../scripts/check.py) · [仅留在开发机的原始文件](paths.md)

- `annotation_projection.json` 给出可复现训练标注的投影参数。反推值仅用于复现。
- `stereo_by_date.json` 给出按日期拟合的列向量变换 X_right = R @ X_left + t，单位为米。
- `egofishbody_out_of_fov.csv` 列出 30 个点的样本、图像路径、关节编号和夹角，索引从 0 开始。
- `metrics.json` 记录全量统计。使用 Python 和 NumPy 运行 `python -B scripts/check.py /path/to/EgoSMPLX_annotations`，可用本地或已挂载的五份 NPZ 复核投影、双目相对变换及 EgoWholeBody 旋转矩阵。脚本不读取远端凭证，不含另行执行的原始标注对照和参数拟合步骤。

## EgoPW 主点复核

对当前标注，推荐 [egowholemocap 的 fisheye.calibration.json](https://github.com/jianwang-mpi/egowholemocap/blob/main/mmpose/utils/fisheye_camera/fisheye.calibration.json)。与 [SceneEgo 的 fisheye.calibration_05_08.json](https://github.com/jianwang-mpi/SceneEgo/blob/main/utils/fisheye/fisheye.calibration_05_08.json) 的双向多项式相同。两份文件保留在开发机的相机核查目录。按作者的 [world2camera](https://github.com/jianwang-mpi/egowholemocap/blob/main/mmpose/utils/fisheye_camera/FishEyeCalibrated.py) 只使用径向多项式和主点，不额外施加仿射项。

开发机上的 `check_egopw_centers.py` 另做了主点检查。留存首帧的 15 个点经六位小数舍入，直接用 05_08 与默认文件的中位误差分别为 44.84757 px 和 0.00021 px。默认文件主点 (659.708711, 530.055662) px 与全量核查所用主点仅相差 0.00002812 px。将该距离加到上次全量最大误差，得到原精度 1,996,500 个点的误差上界 0.000496 px。本次使用样本复投影及全量误差上界推算，未重新下载 NPZ。原有 metrics.json 和 annotation_projection.json 保持首次核查记录。
