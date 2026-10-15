# FWAF-VID 配置（v0.2）

这些文件用于 VINS-Fusion ROS 2 与同步后的 FWAF-VID 数据。六份完整估计器配置
均列出扑翼扩展参数，默认关闭扩展、使用传统预积分分支；不需要另找增量文件。
主配置按“改进一：扑翼预积分”“改进二：无结构初始化”“回环模块”和“通用配置”独立分区，
两项改进的参数不交叉排列；削顶参数集中在预积分区，初始化的削顶拒绝选项复用该区量程候选。
均启用 OpenCV CUDA 特征跟踪，并保留 CPU Ceres 后端。
既有 `Outdoor_08` 四组合基准中，Ceres CUDA 在小规模滑窗问题上约慢 2 至 3 倍；
OpenCV CUDA 将单目/双目 CPU 占用分别从约
`112%/149%` 降至 `65%/61%`，因此最终使用 `use_gpu=1`、
`use_gpu_acc_flow=1`、`use_gpu_ceres=0`。这些是既有条件下的观测，不是全数据集性能保证。

## 选择配置

| 相机安装方式 | IMU | 单目 | 双目 |
| --- | --- | --- | --- |
| 任意 D435i 安装方式 | D435i 内置 | `d435i_imu_mono.yaml` | `d435i_imu_stereo.yaml` |
| 前视 | CUAV V5+ | `cuav_imu_forward_mono.yaml` | `cuav_imu_forward_stereo.yaml` |
| 下倾 45 度 | CUAV V5+ | `cuav_imu_45deg_mono.yaml` | `cuav_imu_45deg_stereo.yaml` |

数据集 README 标明了各序列的安装方式。D435i 内置 IMU 与相机刚性连接，
因此不需要单独区分前视和下倾配置。

## 可选无结构单目初始化（DRT-L/T + 第三方 VI-BA）

回环参数已直接列入六份主配置，默认`loop_closure_enabled: 0`。启动方法、CPU/GPU边界、
参数来源与推荐起点见[回环配置说明](../../loop_fusion/docs/loop_configuration.md)。
它与前端`use_gpu`、扑翼预积分和无结构初始化三个开关互相独立；设为1仍需要启动回环进程。

六份主配置现直接列出28个`structureless_*`选项，默认`structureless_initialization: 0`，
保留原初始化；与扑翼预积分开关独立。仅在单目配置`imu: 1 / num_of_cam: 1`下可开启：

```yaml
structureless_initialization: 1
structureless_init_drt_mode: 0 # 0=DRT-L松耦合，1=DRT-T紧耦合
structureless_init_refine: 1
structureless_init_diagnostics: 1
```

双目配置开启时明确报错，不暗中切换单目。`drt_mode=0/1` × `refine=0/1`为四种模式。
种子为固定官方DRT-L/T核心，第三方只修改L的输出坐标；本项目统一重力交接。
旧独立VI-BA已移除，第三方VI-BA经容量/流形导数/预积分接口修正移植，非旧实验二进制。
官方gyro自带200次/Cauchy/DOGLEG，无旧秒预算。第三方BA默认1000次/0.5秒/最多3轮，
不含种子、构图和交接开销；需重新编译，不能仅改配置使用旧安装二进制。
失败不回退SfM或择优，逐窗口原因写`initialization_diagnostics.csv`。所有门槛/预算
仍是工程候选，不是扑翼标定；不改变D435i4g候选、CUAV六个0和原噪声/几何标定。
完整原理、参数默认/单位/范围/来源、相关性近似、交接和验收边界见
[实现说明](../../vins/docs/structureless_initialization.md)。运行副本也可以通过
`VINS_CONFIG_OVERRIDE`最后覆盖这些参数，OpenCV标定矩阵不重新序列化。

## 扑翼扩展预积分：直接在所选主配置中启用

例如编辑 `d435i_imu_mono.yaml` 的顶部字段：

```yaml
imu: 1
flapping_preintegration_enabled: 1
flapping_frequency_hz: 0.
diagnostics: 1
```

然后正常启动 `vins_node`，无需额外 include 或在代码中切换版本。版本号仅用于
外部推导/实验文档，当前代码与配置使用功能名。默认是实验性单谐波模型，启用后
联合估计周期系数、保留共享 IMU 样本关联，并在已确认量程的轴启用削顶观测。

| 配置键 | 默认 | 单位、范围及作用 |
|---|---:|---|
| `flapping_preintegration_enabled` | 0 | 仅 0/1；1 需要 `imu: 1` 和正的测量噪声标准差 |
| `flapping_frequency_hz` | 0 | Hz；0 自动候选，正值固定候选，必须在下方区间内；仍检查信号及采样带宽 |
| `flapping_observer_window_s` | 2 | 秒，[1,10]；历史窗口**同时作为系数边界 AR(1) 衰减时间**，不是纯性能开关 |
| `flapping_min_frequency_hz` | 2 | Hz，>0；与 max 一起限定候选区间 |
| `flapping_max_frequency_hz` | 30 | Hz，>min；实际还限制为 `0.35 / sample_period` |
| `flapping_nuisance_fraction` | 0.05 | 无单位，[0,0.25]；系数平稳先验标准差/观测谱幅，不是硬幅值上限或已标定噪声比例 |
| `imu_clipping_limits` | 按 IMU，见下文 | `[acc_x,acc_y,acc_z,gyr_x,gyr_y,gyr_z]` 对称发布阈值；前三项 m/s²，后三项 rad/s；有限、非负；0 禁止该轴恢复 |
| `imu_clipping_excess_prior_scale` | 0.5 | 无单位，>0；潜在噪声前输出相对平台余量的先验标准差/对应轴阈值 |
| `diagnostics` | 0 | 仅 0/1；启用帧级诊断，有少量性能开销 |
| `flapping_shared_boundary_samples` | 1 | 0/1，无单位；1为正式共享模型，0仅用于正常边界噪声独立消融，削顶潜变量仍共享；不标定硬件量程 |
| `ablation_force_oldest_marginalization` | 0 | 0/1，无单位；1使传统IMU分支也强制MARGIN_OLD，以隔离边缘化策略，不改变扩展分支已有要求 |
| `mechanism_diagnostics` | 0 | 0/1，无单位；约1Hz残差/局部信息诊断及首次优化前完整种子/特征记录；非完整后验，有额外性能开销 |

### 三个容易混淆的开关含义

- 扩展开关 0：使用传统因子，不会进行联合周期补偿或削顶恢复。审计后的通用修正仍有效。
- 扩展开关 1，`flapping_nuisance_fraction: 0`：禁止周期扣除，但保留扩展共享样本和已确认削顶模型。
- `imu_clipping_limits` 某轴为 0：**该轴不分类、不恢复削顶**；不影响已启用的周期模型。

频率候选不等于机械翼频；IMU 无法独立区分真实周期运动与附加扰动。
配置的 2–30 Hz 是搜索范围，不是从 FWAF 数据确认的共同翼频。量程必须确认
实际设备设置、单位、对称阈值、量化及 hard-clipping 输出链路，不能填观测最大值。
若后续样本超出配置阈值，停止该轴新的分类，但不会撤销已经边缘化的旧信息；应核验后重启。

当前只支持对称正负阈值，不支持不对称量程。余量先验不是平台幅值的自动辨识；
需要设备/动力学资料或高量程参考验证。基础 Allan/Kalibr 噪声不被运动谱方差替换。

### FWAF-VID 发布输出复核后的取值

- D435i 两份配置现按用户要求做4g候选实验：
  `[39.226600646972656,39.226600646972656,39.226600646972656,17.453292846679688,17.453292846679688,17.453292846679688]`。
  19 条序列、344720 条 IMU 的三轴陀螺均有同值正负平台、没有超限；使用实际存储
  SI 值，而不是四舍五入后的 17.45。它是本数据集已验证的输出阈值，不是通用硬件标定。
- D435i 加计有 ±39.226600646972656 平台，但联合话题的加计已经插值；静态18/19/20
  还各有一个 y 轴超限样本。当前观测模型不包括原生 accel→插值/外推链路，因此
  原先保守设置为三轴0；现显式以检测4g平台开展恢复实验，**不代表其已确认为统一发布
  硬阈值**。超限仍会停止该轴后续分类，其他参数不变；记录见 `results/fwaf_acc_4g_trial/README.md`。
- CUAV 四份配置：六个0。`/mavros/imu/data` 是滤波融合发布流，未找到已确认的
  发布硬阈值；不能把它的最大观测或 D435i 阈值填进去。

逐轴正负样本、平台长度、静态超限时刻以及 SDK/ROS/MAVROS 链路证据见工作区
`results/fwaf_clipping_audit/README.md`。其他周期/余量先验仍是实验默认值，不冒充数据标定值。

### 批处理：只使用主配置，不再维护重复选项文件

原开发工作区的扑翼批处理复制对应主配置，**只把扩展开关设为1**，保留该主配置的
量程、周期设置和先验。这些历史专项批处理不随v0.2发布；发布版使用下方统一入口，
不自动播放数据集。两项改进仍默认关闭。
明确的自定义消融仍可使用 `VINS_CONFIG_OVERRIDE=/path/to/custom.yaml`，无默认值。
只支持表中的平坦字段，按键替换；重复、旧前缀、拼写错误或类型错误报错。
显式自定义覆盖最后生效，因此可以有意改变开关或物理参数，实际值留证于 effective_config.yaml。
单目/双目及六种配置可使用同一统一入口，例如先将选定配置的扩展开关显式设为1：

```bash
python3 scripts/run_vins_with_loop.py config/FWAF-VID/d435i_imu_stereo.yaml --output results/fwaf_manual_stereo
python3 scripts/run_vins_with_loop.py config/FWAF-VID/cuav_imu_45deg_mono.yaml --output results/fwaf_manual_mono
```

参数来源以主配置为准；实验入口不意味着精度达标。此前Outdoor_01 开启/禁用gyro
削顶的两次扩展回放均有严重漂移，详见工作区 `results/fwaf_clipping_audit/paired_report/`。
旧环境名 `VINS_CONFIG_APPEND` 仍作兼容别名，但实际语义是替换、不是追加；两个环境名
不能指定不同文件。测试编译目录可用 `FLAPPING_TEST_BUILD_DIR` 设置，不包含版本号。

历史记录中的名称迁移（只改新运行配置，不修改旧实验留证文件）：

| 原键 | 当前键 |
|---|---|
| `v02_enabled` | `flapping_preintegration_enabled` |
| `v02_frequency_hz` | `flapping_frequency_hz` |
| `v02_observer_window_s` | `flapping_observer_window_s` |
| `v02_min_frequency_hz` | `flapping_min_frequency_hz` |
| `v02_max_frequency_hz` | `flapping_max_frequency_hz` |
| `v02_periodic_fraction` | `flapping_nuisance_fraction` |
| `v02_confirmed_range` | `imu_clipping_limits` |
| `v02_excess_scale` | `imu_clipping_excess_prior_scale` |

旧名称不再被运行配置解析器接受，避免旧开关静默失效。完整数学取舍见
[实现说明](../../vins/docs/flapping_preintegration.md)。

## 标定映射

- ROS bag 输入为 RealSense 已矫正的 `image_rect_raw`。`left.yaml` 和
  `right.yaml` 使用数据集原始 VINS 配置提供的共同 rectified 内参和零畸变；
  不再对图像重复应用 Kalibr 的 radtan 畸变模型。
- **六份运行配置直接写参数数值**，不需要依赖标定文件路径。`T_cam_imu0/1`
  是从对应 Kalibr camchain 原样摘出的 4×4 数值，方向 IMU→相机，平移单位 m；
  VINS 内部只负责取完整逆矩阵成为相机→IMU/body 的外参。调外参直接修改矩阵，
  不要把其平移当作 `body_T_cam` 的平移。旧配置仍可用 `body_T_cam*`。
- `acc_n/gyr_n/acc_w/gyr_w` 在 YAML 内直接写 imu_util/Allan `x/y/z` 三轴
  原始值；`imu_noise_is_density: 1` 声明为连续时间密度，传统分支按 `dt`，
  扩展测量按原始采样周期离散化。CUAV 滤波输出噪声未必等于原始采样标定。
- `td` 在 YAML 内直接写 Kalibr cam0 `timeshift_cam_imu`（秒），
  符号是 `t_imu = t_image + td`。VINS 仅支持一个 `td`；双目 cam1 的不同值
  在配置注释里列明，不能错误地当成已独立补偿。
- 如需恢复之前的外部文件直读方式，仍可选择互斥的 `kalibr_camchain` 和
  `imu_allan` / `kalibr_imu`；这只是可选入口，不是 FWAF 运行配置的依赖。
- `focal_length` 使用 rectified 焦距，使关键帧视差、RANSAC 阈值和视觉残差
  权重与 FWAF-VID 的像素尺度一致。
- 输入话题使用数据集同步话题表，而不是运行 Kalibr 时使用的临时话题名称。
- 调参后运行批处理会复制这份 YAML 为 `effective_config.yaml` 留证；早期
  `results/v0_fwaf_full` 的 72 次实验使用外部标定读取，但标定数值与现在的
  内联配置相同。旧实验不会被报告脚本伪装成用新配置重新执行。
- 临时诊断开关 `diagnostics: 1` 在 `output_path/intermediate.csv` 输出每帧对齐
  时间、IMU 样本/间隔、预积分 `dp/dv/dq`、协方差对角项、偏置及特征数。
  该日志在后端帧级记录，非每次 Ceres 因子评估；批处理默认开启，可设置
   `VINS_DIAGNOSTICS=0` 关闭。诊断也会产生少量性能开销。

诊断开启时两分支均写 `flapping_diagnostics.csv`（不带版本前缀）：频率候选、置信度、
采样周期、准备/求解/优化与边缘化耗时、排队情况、显式样本/削顶轴数量及量程冲突；
`flapping_enabled` 标明实际开关，关闭分支的候选/冲突诊断不进入扩展因子。
两分支另写 `backend_frame.csv`，计时包括IMU就绪后的测量提取、传播、初始化、
优化/边缘化与发布，不包含等待IMU或前端；记录每帧接受状态、重启分段和队列。
`intermediate.csv` 仍记录保留的传统预积分缓存，不应拿它的协方差代表扩展条件因子。

机制消融开关来源是实验设计，不是传感器物理先验，默认行为保持不变。
`mechanism_diagnostics.csv` 在Ceres求解后、旧边缘化先验销毁前写入；其局部信息代理
只使用单区间条件协方差、当前样本先验GN曲率与平稳周期系数先验，忽略跨区间
相关、AR(1)边界、视觉和已边缘化信息，不能用来声称全图IMU权重或状态置信度。
`initial_seed.csv`/`initial_features.csv` 在首次成功单目初始化、首次非线性优化前记录。
求解预算、噪声分项等显式覆盖允许 `max_solver_time`、`max_num_iterations` 及四项
IMU标准差参数；它们仅作用于运行副本，不覆盖正式标定。噪声向量必须恰为三项。

其他配置语义已核对：`freq` 是后端输入频率，0 表示全部有效帧，前端仍跟踪每帧；
`F_threshold` 所在 `rejectWithF()` 当前没有被跟踪主线调用；`max_solver_time` 只管
Ceres 软预算且 MARGIN_OLD 使用 0.8 倍，不保证总帧耗时；扩展模式固定 MARGIN_OLD，
`keyframe_parallax` 不再决定边缘化方向。`load_previous_pose_graph`、`save_image`
和 `pose_graph_save_path` 属于另行启动的 loop_fusion，不会在仅运行 vins_node 时自动启用回环。

全量顺序实验（仅本地存在话题的组合）：

```bash
bash scripts/run_fwaf_v0_all.bash --dry-run
bash scripts/run_fwaf_v0_all.bash --resume
python3 scripts/report_fwaf_v0.py report
python3 scripts/evaluate_fwaf_v0.py
```

该脚本按数据集作者安装视角选择 CUAV 前视/下倾 45 度配置，D435i 使用内置
IMU 标定；所有可用组合均单目/双目、1.0x、无 RViz、OpenCV GPU、CPU Ceres。
缺失话题记为 SKIP。主精度协议使用 `GT/full` 按
`results/fwaf_all_batches/fwaf_sequences.yaml` 的逐序列着陆去尾值截断；
`GT/eval` 作者短区间另列，不与主协议混算。报告的 ATE/RPE 都只对位置评估：
室外 GNSS 非 RTK fixed，室内 UWB 存在大跳变，静态扑翼缺位姿真值。

运行示例：

```bash
source /home/yzy/Desktop/VINS-FUSION/setup_vins.bash
ros2 run vins vins_node /home/yzy/Desktop/VINS-FUSION/src/VINS-Fusion-ROS2-Humble/config/FWAF-VID/d435i_imu_stereo.yaml
```
