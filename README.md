# FW-VINS-FUSION v0.2

**当前版本：v0.2，代码分支：[`V0.2`](https://github.com/yujiaran520/FW-VINS-FUSION/tree/V0.2)。**
本版基于 V0.1 经典中点基线，加入官方 **DRT-L/T＋第三方无结构 VI-BA 修正移植**四种
单目惯性初始化模式，保留原 SfM、VINS-Fusion 有结构滑窗后端和单/双目功能。
不使用旧 V1.x 的 Gal(3) 实现；`V1.1`、`V1.2` 分支已退役删除。

本项目面向扑翼飞行机器人的视觉惯性定位研究，基于
[VINS-Fusion](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion) 和
[ROS 2 Humble 移植版](https://github.com/fanhong-li/VINS-Fusion-ROS2-Humble)。
**仍是实验代码，不应直接用于安全关键飞行。**

## 版本定位

| 分支 | 预积分 | 重点 |
| --- | --- | --- |
| `V0` | 原始经典中点 | 上游 ROS 2 基线 |
| `V0.1` | 经典中点 | FWAF 标定语义、CUDA 前端、诊断及可复现评估的历史基线 |
| **`V0.2`** | **经典中点；可选实验性扑翼扩展** | **当前版本：DRT-L/T＋无结构 VI-BA 四模式、独立回环配置与完整轨迹评估** |
| `main` | 历史代码 | 导航兼容分支；不是 v0.2 代码镜像，请切换 `V0.2` |

v0.2 不宣称全面优于原 SfM。最新 EuRoC 单次对照中，DRT-L-only 仅 2/5 初始化交接；
L＋VI-BA 在4/5条可评分局部轨迹上改善，但含1项进程审计不完整记录，严格统计为3/4。
MH_03 新法均更差，主要收益集中于 MH_05。详情见[实验摘要](docs/euroc_mh_v0.2.md)。

## 本版改进

- 新初始化总开关 `structureless_initialization` 默认0，保留原 SfM；仅单目＋IMU可开启。
  官方 DRT-L/T 固定核心作为唯一种子，`drt_mode` × `refine` 预声明四种模式，失败不回退
  SfM、不自动换方法、不使用GT选解。第三方 BA 采用动态11状态、真实四元数流形、自动求导、
  完整 VINS 协方差置换、私有重积分与终态验收，**不是未经修改的论文作者官方实现**。
- 扑翼扩展为独立实验模块，`flapping_preintegration_enabled` 默认0；回环开关独立，
  CPU Ceres 图优化不因前端GPU而改成CUDA。新发布不增加扑翼数据集实验。
- 六份 `config/FWAF-VID/` 配置直接包含 D435i/CUAV 前视、下倾 45 度
  单目/双目的 **Kalibr `T_cam_imu` 原始方向数值**、相机到 IMU 的时间偏移
  `td` 以及 imu_util/Allan 四组三轴噪声，均有中文来源和单位注释。VINS
  在内存中求完整刚体逆变换；调参直接改 YAML，不依赖原始标定文件。
- 显式支持连续时间 IMU 噪声密度，根据实测 `dt` 离散化；旧配置仍可按原有
  离散噪声语义加载。修正双目在线时间偏移 Jacobian 与可配置前端/后端频率。
- OpenCV CUDA 加速角点与光流、CPU Ceres 优化；提供时间戳、图像尺寸、
  重启/退出保护。GPU 模式需要具备 `cudaoptflow`、`cudaimgproc` 等模块的
  OpenCV 构建；当前代码不承诺普通系统 OpenCV 的纯 CPU 编译兼容。
- `diagnostics: 1` 可在输出目录写 `intermediate.csv`，记录逐后端帧 IMU
  区间、预积分 `dp/dv/dq`、协方差对角线、偏置及特征数。
- `scripts/` 可按序列和传感器独立运行 1.0x、无 RViz、OpenCV GPU/CPU Ceres
  的实验，并从轨迹与独立参考生成中文报告、同序列叠图和效能图。

标定方向、相机 rectified 内参及具体值见
[FWAF 配置说明](config/FWAF-VID/README.md)。相机图像为已矫正的
`image_rect_raw`，**不能**将原始 Kalibr radtan 内参直接套用。

## 初始化模式

在 `config/euroc/euroc_mono_imu_config.yaml` 或任一 FWAF 单目配置中设置：

```yaml
structureless_initialization: 1   # 0=原SfM；1=所选DRT模式
structureless_init_drt_mode: 0    # 0=L，1=T
structureless_init_refine: 1      # 0=不加BA，1=加修正移植VI-BA
flapping_preintegration_enabled: 0
```

| 方法 | initialization | drt_mode | refine |
|---|---:|---:|---:|
| 原SfM | 0 | — | — |
| DRT-L | 1 | 0 | 0 |
| DRT-L＋VI-BA | 1 | 0 | 1 |
| DRT-T | 1 | 1 | 0 |
| DRT-T＋VI-BA | 1 | 1 | 1 |

双目或无IMU启用新初始化会报错。全部28项参数、0.5秒累计Ceres软预算、验收及交接边界见
[初始化说明](vins/docs/structureless_initialization.md)；移植差异见
[PORTING.md](vins/third_party/structureless_vi_ba/PORTING.md)。

## 构建与运行

需要 Ubuntu 22.04、ROS 2 Humble、Eigen3、Ceres 2.1、yaml-cpp、CUDA
OpenCV（含上述模块）及匹配该 OpenCV 的 `cv_bridge`。安装包或编译环境依
本机配置为准；单一 OpenCV/Ceres 运行时应避免 ABI 混用。

```bash
git clone --branch V0.2 https://github.com/yujiaran520/FW-VINS-FUSION.git ~/FW-VINS-FUSION
cd ~/FW-VINS-FUSION
source /opt/ros/humble/setup.bash
colcon build --symlink-install --base-paths camera_models vins loop_fusion global_fusion \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
source install/setup.bash
ros2 run vins vins_node \
  "$PWD/config/euroc/euroc_mono_imu_config.yaml"
```

配置中的 `output_path` 默认 `/tmp`，批处理会复制有效配置并设置独立输出
目录。自定义依赖可先设置 `OpenCV_DIR/Ceres_DIR/cv_bridge_DIR`；本地兼容目录可用
`VINS_DEPENDENCY_PREFIX=/absolute/dependency/install source setup_vins.bash`。不可混用不同OpenCV ABI。
当前前端源码编译仍需要CUDA OpenCV头文件；`use_gpu: 0`只是运行时CPU选项，不表示系统OpenCV即可编译。

回环词袋不上传，需要时从上游下载到本仓库的 **`support_files/`**：

```bash
curl --fail -L https://raw.githubusercontent.com/HKUST-Aerial-Robotics/VINS-Fusion/master/support_files/brief_k10L6.bin \
  -o support_files/brief_k10L6.bin
```

无词袋也可构建；启用回环前需补齐词袋并重新安装或配置绝对路径。
[统一启动脚本](scripts/README.md)可按配置启动VIO及可选回环，不启动bag或RViz。

## 验证与文档

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s scripts -p 'test_*.py'
colcon test --packages-select vins loop_fusion --event-handlers console_direct+
colcon test-result --verbose
```

Python依赖为 NumPy、SciPy、PyYAML、Matplotlib、OpenCV。随仓库提供合成测试夹具，不依赖私有数据集
或本地 `results/`；测试不播放bag。数值测试通过不等于实机飞行可靠性认证。

- [v0.2 更新记录](CHANGELOG.md) / [发布范围与复核](docs/v0.2.md)
- [本次发布验证范围](docs/validation_v0.2.md)
- [EuRoC MH五序列单次对照摘要](docs/euroc_mh_v0.2.md)
- [脚本入口与复现协议](scripts/README.md)
- [扑翼扩展](vins/docs/flapping_preintegration.md) / [回环配置](loop_fusion/docs/loop_configuration.md)

## FWAF-VID 历史基线实验与报告

**本仓库不包含 bag、GT 或既有实验结果。**将 FWAF ROS 2 bag 放到
`data/ROS2/FWAF-VID/<序列名>/`，并将动态序列的 TUM 参考放到
`data/ROS2/FWAF-VID/GT/full/`，作者短区间放到 `GT/eval/`；也可将
`FWAF_DATA_ROOT` 指向外部 FWAF 数据根目录。随仓库提供的
[`manifest.csv`](config/FWAF-VID/manifest.csv) 为该批已转换 bag 的话题
清单，其他转换版本需核对话题/持续时间。实际运行时必须有对应话题。

```bash
cd ~/FW-VINS-FUSION
bash scripts/run_fwaf_v0_all.bash --dry-run
bash scripts/run_fwaf_v0_all.bash --resume
python3 scripts/report_fwaf_v0.py report
python3 scripts/evaluate_fwaf_v0.py
python3 scripts/test_evaluate_fwaf_v0.py
```

脚本需要 Python 3 的 NumPy、Matplotlib、PyYAML。运行结果默认放在
`results/v0_fwaf_full/`，含 `report.md`、`evaluation.md`、`accuracy.csv`、
`accuracy_eval.csv`、逐序列四条件对比图及逐运行 `vio.csv/intermediate.csv`。
自定义 ROS/依赖环境可通过 `FW_VINS_SETUP` 指向 setup 脚本，或用
`VINS_NODE_BINARY` 指定安装的本分支估计器二进制，避免使用其他版本节点。

既有本地全量实验用**数值等价的外部标定读取配置**运行 22 个序列、72 个有
话题组合：71 个有轨迹、1 个 `Indoor_16` 下倾单目未初始化，16 个因缺 IMU
话题无法运行；13 个有轨迹组合的输出跨度不足 bag 时长 80%。它们不是新内联
配置在 GitHub 上自动重新跑出的实验；新内联配置另经实包单目/双目烟测。

主评估使用 `GT/full` 加
[`evaluation_intervals.yaml`](config/FWAF-VID/evaluation_intervals.yaml)
记录的人工着陆去尾时间；作者 `GT/eval` 是另一个更短的选段，单独计算，
不可和主指标合并。ATE 使用固定尺度 SE(3) 位置配准，平移 RPE 为 1/5 秒
间隔，Sim(3) 比例只用于**尺度诊断**。室外位置来自非 RTK-fixed GNSS，
室内 UWB 存在严重跳变，静态扑翼没有本地位置真值；这些数值是参考一致性
而非动捕级精度，室内/静态不能据此宣称绝对定位性能。

## 来源与许可

本项目保留上游 VINS-Fusion 和 ROS 2 移植版作者的代码版权与许可声明。
官方DRT与第三方VI-BA的固定commit、原文件哈希、GPL及Sophus许可证均随
`vins/third_party/`发布；第三方BA并非已确认的论文作者官方实现，修正移植不宣称严格论文复现。
使用 Ceres、DBoW2、camodocal 相机模型及 GeographicLib 等第三方组件时
应分别遵循其许可。本项目按 [GPL-3.0](LICENCE) 发布，软件按原样提供，
不附带适航、安全性或定位精度保证。
