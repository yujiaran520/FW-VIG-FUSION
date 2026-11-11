# FWAF-VID 配置

六份配置使用数据集同步话题、OpenCV CUDA 特征跟踪和 CPU Ceres。
扑翼预积分、无结构初始化和回环均默认关闭，模块开关独立。

## 选择配置

| 相机安装方式 | IMU | 单目 | 双目 |
|---|---|---|---|
| 任意 D435i 安装方式 | D435i 内置 | `d435i_imu_mono.yaml` | `d435i_imu_stereo.yaml` |
| 前视 | CUAV V5+ | `cuav_imu_forward_mono.yaml` | `cuav_imu_forward_stereo.yaml` |
| 下倾45度 | CUAV V5+ | `cuav_imu_45deg_mono.yaml` | `cuav_imu_45deg_stereo.yaml` |

在工作区根目录运行：

```bash
source setup_fw_vig_fusion.bash
python3 scripts/start_fw_vins.py \
  src/FW-VINS/config/FWAF-VID/d435i_imu_mono.yaml \
  --output results/new_run
```

入口不播放 bag 或启动 RViz；输出目录须新建或为空。
`--override path/to/options.yaml` 可覆盖明确的模块参数，保留原标定矩阵文本。

## 模块参数

- `flapping_preintegration_enabled`：启用实验性联合周期／共享样本模型。
  频率候选不是机械翼频认证，IMU 无法独立区分真实周期运动与扰动。
  完整模型和参数见 [扑翼预积分](../../fw_vins/docs/flapping_preintegration.md)。
- `structureless_initialization`：仅单目＋IMU；`structureless_init_drt_mode: 0|1` 选择 DRT-L/T，
  `structureless_init_refine: 0|1` 控制第三方 VI-BA。失败不回退 SfM，不支持双目偷偷转单目。
  日常保留总开关、模式、精化、诊断与软预算，其余使用代码默认值；见
  [初始化说明](../../fw_vins/docs/structureless_initialization.md)。
- `loop_closure_enabled`：统一启动入口据此创建回环进程；仅运行 VINS 不会自动启用回环。
  词袋、BRIEF 模式路径和话题前缀必须匹配部署，GPU 开关与 VIO 前端独立；见
  [回环说明](../../fw_loop_fusion/docs/loop_configuration.md)。

## 标定与适用边界

- 输入为已经矫正的 `image_rect_raw`；`left.yaml`／`right.yaml` 使用 rectified 内参与零畸变，
  不能再次应用原始 radtan 畸变。
- `T_cam_imu0/1` 为 Kalibr 的 IMU→相机变换，平移单位米；VINS 内部取完整逆矩阵。
  不要将其平移直接当作 `body_T_cam` 的平移。
- `acc_n/gyr_n/acc_w/gyr_w` 保留原 Allan／Kalibr 三轴值；`imu_noise_is_density: 1` 表示连续时间密度。
  CUAV 滤波发布噪声不一定等于原始采样噪声。
- `td` 满足 `t_imu = t_image + td`；VINS 只有一个 `td`，双目 cam1 不同偏移不能当作独立补偿。
- D435i 配置的加计 4g 候选为 `39.226600646972656 m/s²`，陀螺阈值为
  `17.453292846679688 rad/s`。联合话题加计已插值且存在超限样本，4g 候选并非已确认的统一硬阈值。
- CUAV 六轴量程为0：禁用该轴削顶分类／恢复，不能用观测最大值替代已确认的发布阈值。
  若后续样本超限，代码停止该轴的新分类，但不会撤销已边缘化的信息。
- `freq: 0` 表示全部有效后端输入；前端仍跟踪每帧。Ceres 软预算不是总帧耗时保证。
  扩展模式固定 MARGIN_OLD，`keyframe_parallax` 不再决定边缘化方向。
- `diagnostics` 会增加日志和计算开销；局部信息代理不是全图后验或最终置信度。

旧版本键不被解析器接受。实验结果与历史协议仅保留在工作区 `results/`，不作为发布使用步骤。
