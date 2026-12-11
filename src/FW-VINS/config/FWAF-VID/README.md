# FWAF-VID 配置

六份配置使用数据集同步话题、OpenCV CUDA 特征跟踪和 CPU Ceres。
三项改进（扑翼预积分、无结构初始化、滑窗后端）及回环均默认关闭。

## 选择配置

| 相机安装方式 | IMU | 单目 | 双目 |
|---|---|---|---|
| 任意 D435i 安装方式 | D435i 内置 | `d435i_imu_mono.yaml` | `d435i_imu_stereo.yaml` |
| 前视 | CUAV V5+ | `cuav_imu_forward_mono.yaml` | `cuav_imu_forward_stereo.yaml` |
| 下倾45度 | CUAV V5+ | `cuav_imu_45deg_mono.yaml` | `cuav_imu_45deg_stereo.yaml` |

在工作区根目录运行：

```bash
source setup_fw_vig_fusion.bash
python3 -m fw_vig_fusion.fw_vins_launcher \
  src/FW-VINS/config/FWAF-VID/d435i_imu_mono.yaml \
  --output results/new_run
```

入口不播放 bag 或启动 RViz；输出目录须新建或为空。
`--override path/to/options.yaml` 可覆盖明确的模块参数，保留原标定矩阵文本。

## 模块参数

- `flapping_preintegration_enabled`：启用实验性联合周期／共享样本模型。
  频率候选不是机械翼频认证，IMU 无法独立区分真实周期运动与扰动。
  完整模型和参数见 [扑翼预积分](../../fw_vins/docs/flapping_preintegration.md)。
- 改进二 `structureless_initialization`：0 保留原初始化，1 启用，仅支持单目＋IMU。
  `structureless_init_static_fallback` 默认 1，动态被拒绝后同次尝试静态锚点；设 0 则仅动态。
  两者都失败则等下一窗，不回退 SfM。总开关为 0 时回退不生效。`structureless_init_drt_mode` 和 `structureless_init_refine`
  仅选择动态分支的 DRT-L/T 和 VI-BA。静态回退阈值使用代码默认值，见
  [初始化说明](../../fw_vins/docs/structureless_initialization.md)。
- `loop_closure_enabled`：统一启动入口据此创建回环进程；仅运行 VINS 不会自动启用回环。
  词袋、BRIEF 模式路径和话题前缀必须匹配部署，GPU 开关与 VIO 前端独立；见
  [回环说明](../../fw_loop_fusion/docs/loop_configuration.md)。

### 改进三：滑窗后端

- **3a 多帧 SVD 深度初值**（`multiframe_svd_enabled`，默认 `0`）：仅单目＋IMU，与实验性 `delayed_depth_admission` 互斥。
  初始化交接后，未优化轨迹首次符合滑窗优化条件（至少四帧观测）时尝试一次。用已有深度及锚帧与各帧配对所得深度作候选，
  按内点数、截断重投影误差、射线几何条件依次选优。若至少有两个几何合格的非锚帧内点，用一维 SVD 精化。
  候选连同锚帧不足两个内点时，依次回退到有效旧深度、几何条件最好的有效配对、原 5 m 默认初值。
  内点只用于计算深度初值；滑窗仍按原规则使用观测。默认关闭是因为点级误差优势未稳定转化为整段轨迹收益。
- **3b 残差核加权**（`backend_loss_enabled`）：`0` 或缺省保留 IMU 无核、视觉 Huber(1)。`1` 时，`imu_loss_type` 和 `visual_loss_type` 可各自选 `none`（最小二乘）、`huber`、`cauchy` 或 `soft_l1`。
  `imu_loss_scale` 作用于**白化后的整个 IMU 残差块**（传统 15 维，扑翼 27 维）；`visual_loss_scale` 作用于加权后的视觉重投影残差块。尺度均须有限且大于 0。`none` 不使用尺度。
  Huber 按整个残差块的范数降权，超过尺度的残差仍保留；不会逐维裁剪或删除因子。
  求解与构建新边缘化先验使用同一组核；旧先验不重复加核。扑翼分支的共享样本先验和初始周期系数先验不加 IMU 核。`imu_loss_type: "none"` 可仅调整视觉；无 IMU 时启用 3b 须选择 `none`。

3a、3b 可独立开启。在本目录的单目＋IMU 预设中，设 `backend_loss_enabled: 1` 即启用 IMU Huber(1)；同时设 `flapping_preintegration_enabled: 1` 即对扑翼因子使用同一设置。两者均保持视觉 Huber(1)，不要求开启多帧 SVD。该核尺度不按残差维数自动换算。
兼容 ROS1 的 `combined_huber_enable`、`IMU_huber_value`、`Visual_huber_value`：分别对应总开关、IMU 尺度和视觉尺度；同一参数不要同时写新旧键。

#### 单独试用 3a

把以下内容存为 `svd_override.yaml`，在本页启动命令末尾加 `--override svd_override.yaml`：

```yaml
multiframe_svd_enabled: 1
multiframe_svd_reprojection_px: 3.0     # 单视图内点阈值，归一化平面误差 × focal_length
multiframe_svd_min_depth_m: 0.1         # 候选及投影视图的正深度下限，米
multiframe_svd_min_ray_cross_sq: 1.0e-8 # z 归一化射线叉积模平方下限，无量纲
```

三个阈值须有限且大于 0。正深度门槛用于候选与投影评分，最后的 5 m 回退仍取原默认初值。
旧 YAML 的 `multiview_seed_enabled: 0` 仍可读；旧开关若为 `1`，移除旧键及旧阈值后再用新开关。
可在覆盖文件中增加 `depth_admission_diagnostics: 1`，在 `depth_admission.csv` 中查看逐帧 `svd_attempts`
和 `svd_depth_changes`；后者含回退引起的深度变化。它们不统计 BA 入图或最终深度精度。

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
  扑翼预积分启用时固定 MARGIN_OLD；3a 本身不改变边缘化方向。
- `diagnostics` 会增加日志和计算开销；局部信息代理不是全图后验或最终置信度。

版本号前缀的旧配置键不被解析器接受。实验结果与历史协议见工作区 `results/`。
