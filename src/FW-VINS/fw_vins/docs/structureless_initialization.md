# 改进二：动态优先初始化与静态回退

## 如何选择

仅单目＋IMU可启用，与扑翼预积分独立。下面两项决定走哪条路径：

| `structureless_initialization` | `structureless_init_static_fallback` | 每次初始化的行为 |
|---:|---:|---|
| 0（默认） | 不生效 | 原 VINS 初始化；单目＋IMU 走 SfM |
| 1 | 0 | 只试原改进二的动态 DRT，按配置执行 VI-BA |
| 1 | 1（默认） | 先试原改进二的动态分支；被拒绝后用同一末帧的观测尝试静态锚点和公制交接 |

两分支均未通过时不提交在线状态，后续窗口仍先试动态。损坏的共用输入不触发回退；
动态关键帧滞留时，静态分支可在同一末帧上暂存最近的连续关键帧候选；只有通过交接验收后才替换活动窗口。
旧配置若只有 `structureless_init_rest_first: 0`，继续使用仅动态模式。迁移时用
`structureless_init_static_fallback: 0` 保留该行为，或设 `1` 使用新策略。
若旧值为 `1`，需移除旧开关及旧阈值，再用新开关；新策略没有静态优先模式。

```yaml
structureless_initialization: 1   # 启用改进二；主配置默认0
structureless_init_static_fallback: 1  # 可省略，默认1；改为0即仅动态
structureless_init_drt_mode: 0    # 0=DRT-L松耦合，1=DRT-T紧耦合
structureless_init_refine: 1      # 0仅DRT，1加第三方VI-BA修正移植
```

| 动态分支 | drt_mode | refine |
|---|---:|---:|
| DRT-L | 0 | 0 |
| DRT-L＋VI-BA | 0 | 1 |
| DRT-T | 1 | 0 |
| DRT-T＋VI-BA | 1 | 1 |

`drt_mode` 和 `refine` 只控制动态分支；动态成功时不运行静态分支。
`refine=0`真正不调用Ceres联合求解，但仍执行几何、残差、条件和后端深度验收。
L/T由配置预先确定，不因拒绝自动换另一种，不回退SfM，不按GT选解。

## 来源、许可证与修正边界

- 第三方：<https://github.com/BurhanMuhyiddin/DRT-VIO-INIT-Structureless-VI-BA>，
  commit `1ef55a9310023e38d1c970d7302d16597ef4e3f0`，GPL-3.0。
  不是已确认的论文作者官方实现。原始参考文件、许可证和哈希保留在
  [`fw_vins/third_party/structureless_vi_ba/`](../third_party/structureless_vi_ba/)。
- DRT-L/T直接编译官方 `boxuLibrary/drt-vio-init` 的固定核心，commit
  `fb0ac8d3fc4d9f683888565882838b6f1c330435`；来源/哈希/GPL/Sophus许可证在
  `third_party/drt_vio_init/`。第三方T与官方一致，L求解一致、仅输出重力坐标变换不同。
  为避免重复类/全局变量与两套预积分交叉，采用官方核心＋统一坐标交接，没有运行时回退。
- 不能直接复制第三方原Plus/Jacobian：实测数值差分失败。生产移植使用真实四元数
  manifold＋自动求导，保留第三方的raw射线极线残差、SO(3) Log IMU残差、固定世界重力、
  全部有效共视帧对和DOGLEG/SPARSE_SCHUR图结构。
- 第三方固定10帧数组改为动态完整窗口（当前VINS为11状态），拒绝塌缩基线，不返回假零残差。
  固定首位置与首姿态的yaw规范，**不固定可观测roll/pitch**；接近欧拉图奇异点明确拒绝。
- 保持VINS现有`IntegrationBase`的完整每轴协方差及密度/离散解释，将其残差/协方差
  顺序一起置换为第三方的`[R,V,P,BG,BA]`；状态接口仍为VINS的`[v,ba,bg]`。
  不沿用第三方独立预积分中bias协方差的无dt累计，也不改传感器噪声。原生信息矩阵还
  丢弃运动/bias交叉项与bias非对角项；本移植保留VINS这些项，不宣称加权代价逐位等价。

因此这是**第三方修正移植版**，不是未经修改的第三方二进制，也不继承旧实验精度数值。
具体文件映射和差异见 [移植说明](../third_party/structureless_vi_ba/PORTING.md)。

## 动态分支的计算与交接

1. 校验观测/时间/外参/削顶；复制传统预积分，原测量及在线状态不变。
2. 中点IMU样本送入所选官方DRT-L或DRT-T。两者共享原gyro 200次/Cauchy/DOGLEG，
   无可配置gyro秒预算；保留原求解流程，不在窗口内重新择种子。
3. 检查完整有限种子，记录原重力模长及投影量，按自身重力对齐+Z；P/R/V共旋转，
   body bias不旋转。gravity采用VINS正号：`p''=R*(acc-ba)-g`。
4. refine=1时优化全部P/R/V/ba/bg，重力固定`[0,0,g_norm]`，无地图点/深度变量。
   使用所有通过基线/去旋转视差保护的共视帧对，无旧top-K、单位射线噪声传播或轨迹归一化。
   权重从硬编码458.654/1.5改为实际`focal_length/pixel_sigma`。
5. 私有预积分按当前bias精确重积分；大bias步长触发后续求解轮，不作为物理拒绝门槛。
   终态另建精确重积分图检查RMS与去规范Jacobian条件，不引入人工速度/bias先验。
6. 物理范围、残差、条件、正深度/重投影及数量比例均通过才原子交接。减首IMU位置，
   P/R/V使用相同重力/yaw变换；bias保持body系；在线预积分按每帧bias重建。
   原有有结构后端、滑窗、特征管理和扑翼状态交接保持一致；失败不提交任何在线状态。

## 静态锚点回退

借鉴 OpenVINS 将静止 IMU 种子与公制后端交接分开的做法。静态回退保留按时间排列的图像观测和相邻 IMU 区间，
不受动态窗口隔帧移除影响。旧、新半窗分别统计同一轨迹首末像素距离的均值，以及加速度向量的样本离散度；
图像与惯性判据均通过时，旧半窗末帧作为零速锚点。旧半窗的 IMU 均值给出重力方向、陀螺偏置及沿重力的加计偏置。

静态种子先在回退分支内保存。只在当前滑窗关键帧均可由锚点解释或传播，并通过状态、正深度和重投影验收后交接；
种子未交接不算 VIO 成功，也不供动态分支使用。不补造默认深度，也不对启动后的振翅强制零速。

日常 YAML 省略下列参数，直接使用代码默认值。实验需要时可在覆盖文件中单独指定，
键名加 `structureless_init_` 前缀，值须有限且大于 0。

| 键 | 默认 | 判据 |
|---|---:|---|
| `static_window_s` | 2.0 s | 连续图像检测窗口，按时间分成两半 |
| `static_max_disparity_px` | 10 px | 旧半窗平均位移不超过此值，新半窗须超过 |
| `static_accel_std_thresh` | 1.5 m/s² | 旧半窗加速度离散度上限、新半窗下限 |
| `static_min_tracks` | 15 | 每半窗至少能计算此数量的轨迹首末像素位移 |
| `static_seed_max_age_s` | 4.0 s | 自零速锚点起的候选有效期 |

保留 IMU 连续性、削顶和重力模检查：单个 IMU 采样间隔不超过 65 ms，旧段平均角速度模不超过
0.12 rad/s，平均比力模与重力模之差不超过 0.55 m/s²。配置覆盖与 YAML 共用同一组键。

### 削顶检查的暂存边界

`reject_clipped_imu`已从日常YAML移除，但代码默认仍为1：仅使用公共
`imu_clipping_limits`的非零阈值，发现任一原始样本达到/超过阈值就拒绝该候选。
它不是连续平台识别，不恢复削顶，也不证明候选阈值就是真实硬件量程。
阈值全为0时不做幅值拒绝；NaN/Inf等基本输入检查独立保留。

目前初始化仍复制传统`IntegrationBase`重积分，尚未消费扑翼预积分的削顶隐变量模型。
因此本次不直接关闭检查，也不声称已完成统一削顶处理。后续应在IMU/预积分层统一提供
测量有效性、饱和模型及不确定度，再调整初始化接口和策略，而不是仅删除这一判断。

### 动态分支与共用参数默认值（不要求逐项填写）

除第一项外均加`structureless_init_`前缀。这些选项包含上游常量、数值修正和移植新增的验收条件。

| 键 | 默认 | 单位／作用 |
|---|---:|---|
| structureless_initialization | 0 | 0/1总开关；0=原SfM |
| drt_mode | 0 | 整数0=L，1=T；其他值拒绝 |
| refine | 1 | 0/1，联合VI-BA开关 |
| diagnostics | 1 | 新分支逐尝试诊断 |
| reject_clipped_imu | 1 | 按公共非零imu_clipping_limits拒绝触阈/超限样本，不识别连续平台或恢复幅值 |
| min_tracks / min_pair_tracks | 30 / 15 | >=3；轨迹/深度下限、相邻匹配下限 |
| min_span_s / max_span_s | 0.5 / 5 | 秒；沿用真实保留窗口，不自动扩大 |
| min_parallax_px / min_baseline_m | 1.5 / 0.005 | 等效像素／米；退化几何保护 |
| pixel_sigma | 1.5 | 像素；第三方极线权重=focal_length/pixel_sigma |
| iterations | 1000 | 每轮上限[1,1000]，第三方原值 |
| solver_time_s | 0.5 | 秒；跨轮累计Ceres软预算，不含种子/构图/重积分/SVD/交接 |
| relinearizations | 3 | 最大联合求解轮数[1,10]，终态另加无求解验收轮 |
| huber_sigma | 1 | 第三方视觉核尺度，IMU不加鲁棒核 |
| function_tolerance / gradient_tolerance / parameter_tolerance | 1e-20 | 三项第三方收敛容差，>0；不是精度保证 |
| min_condition_ratio | 1e-6 | (0,1)，列归一化去规范数据Jacobian最小/最大奇异值比 |
| max_visual_rms / max_imu_rms | 3 / 5 | 未鲁棒残差RMS；视觉门槛也用于交接重投影 |
| min_depth_fraction | 0.6 | >=4帧轨迹中所有观测正深度且重投影合格比例 |
| max_speed_mps | 30 | m/s，物理拒绝门槛 |
| max_acc_bias / max_gyr_bias | 2.5 / 1 | m/s²／rad/s，物理拒绝门槛 |
| max_acc_bias_step / max_gyr_bias_step | 0.2 / 0.02 | m/s²／rad/s，只触发重积分，不是绝对bias门槛 |

移除并明确拒绝`structureless_init_max_pairs_per_track`（旧BA专属无效参数）及已废弃
`structureless_init_gyro_time_s`、`structureless_init_gyro_iterations`。旧配置需迁移，不能静默忽略。
所有数值仍是工程候选，尤其保留0.5秒预算不等于第三方无时限原入口。所有共视帧对共享像素，
不是完整相关观测白化；条件代理不是后验不确定度或完整可观测性证明。

## 构建与诊断

```bash
bash build_fw_vig_fusion.bash
source setup_fw_vig_fusion.bash
ros2 run fw_vins fw_vins_node /absolute/path/config.yaml
```

更新代码后重建 `fw_vins`。建议使用 `python3 -m fw_vig_fusion.fw_vins_launcher` 隔离运行输出，
可用 `--vins-binary` 指定节点，并用 `--override` 显式覆盖模块参数；输出目录必须新建或为空。

`initialization_diagnostics.csv` 中 `static_status` 为空表示本次未尝试静态回退；
`dynamic_rejection` 记录先运行的动态分支拒绝原因。`static_seed_time` 和 `static_valid_depths` 分别记录锚点和
通过验收的深度数；`static_accepted` 才表示可交接。`static_ms` 已含在 `total_ms` 中。静态交接时 `seed_backend=static_imu`、
`refinement_backend=none`，`initialization_events.csv` 的交接原因也为 `static_accepted`。
动态路径记录 `seed_backend=official_drt_l|official_drt_t`、`refinement_backend=burhan_viba_port|none`、
`drt_mode`、`native_converged`、`solver_termination`，保留seed/refinement/total分项计时。
native_converged仅指最后Ceres轮CONVERGENCE；生产交接允许预算内可用有限解继续完整验收，
不等同于第三方原入口的只收敛才写回。`seed_solved/refinement_solved/candidate_available`
独立于工程接受，失败有限候选仍可留证评分。未测量的gyro-only时间/尺度/种子条件写NaN。

公共`diagnostics=1`记录SfM/新模块的`initialization_events.csv`运行事件摘要，
不导出离线回放窗口、种子或特征快照。交接后，滑窗按所选 3a／3b 配置工作；
两项均关闭时沿用原两帧深度和残差核设置。现有 `failureDetection()` 不执行在线失败判定。

## 验证边界

`static_initialization` 回归覆盖动态优先、静态锚点、深度不足时延后交接、共用输入拒绝及配置兼容。
动态分支的四模式、残差／雅可比和白化验证见 [移植说明](../third_party/structureless_vi_ba/PORTING.md)。
FWAF-VID 三项改进全开时的静态回退结果和历史对照见 [v0.4 发布说明](../../../../docs/v0.4.md#实验与验证范围)。
