# FW-VIG-FUSION v0.4

**视觉惯性／视觉地图定位融合系统 · ROS 2 Humble · CUDA**

[V0.4 源码](https://github.com/yujiaran520/FW-VIG-FUSION/tree/V0.4) · [更新记录](CHANGELOG.md) · [版本说明](docs/v0.4.md) · [研究目标与进度](改进目标与进度.md) · [FWAF-VID 八组消融](docs/v0.4/中文实验报告.md)

`main` 与 `V0.4` 指向同一发布提交。

总仓库由 **FW-VINS-FUSION** 更名为 **FW-VIG-FUSION**。原视觉惯性模块现在为 **FW-VINS**，
与地图匹配模块 **FW-VPS**、水平状态融合模块 **FW-UKF** 组成完整系统。
展示名称使用连字符，ROS包／Python模块／C++标识符使用下划线。
**本项目仍是研究代码，不具备适航、安全关键飞行或硬实时保证。**

## 系统结构

```text
原始相机 ── 共享CUDA去畸变 ─┬─ FW-VINS（＋IMU）── 原始VIO
                          └─ FW-VPS ───────── 地面点匹配
                                │
             VINS→地图运动对齐／姿态高度补偿
                                │
                   FW-UKF：水平位置与速度
```

|模块|源码目录|ROS包／入口|职责|
|---|---|---|---|
|FW-VINS|`src/FW-VINS/fw_vins`|`fw_vins`／`fw_vins_node`|CUDA视觉前端、单／双目IMU、有结构滑窗后端|
|FW-VPS|`src/FW-VPS`|`fw_vps`／`fw_vps_node.py`|传统AKAZE或SuperPoint＋LightGlue ONNX地图匹配|
|FW-UKF|`src/FW-UKF`|`fw_ukf`／`fw_ukf_node`|四维水平状态，默认融合VIO速度与VPS位置|
|系统集成|`src/fw_vig_fusion`|`fw_vig_fusion`|共享去畸变、自动SE(2)对齐、启动与只读查看器|
|地图工具|`src/fw_map`|`fw_map`|米制GeoTIFF校验及单独授权的地图准备|

`src/FW-VINS`还保留相机模型、可选`fw_loop_fusion`与上游GNSS组件`fw_global_fusion`。
后者不属于默认构建／定位链路；默认运行关闭回环、RViz与飞控集成，不将GNSS／真值输入定位或对齐。

## v0.4 研究目标与进展

![三个研究方向与扑翼平台验证目标](改进目标.jpeg)

| 研究方向 | v0.4 进展与验证边界 |
|---|---|
| 扑翼 IMU 振动下的视觉惯性里程计 | FW-VINS 提供可选的扑翼预积分、无结构初始化、多帧 SVD 深度初值和视觉／IMU 鲁棒核。三项改进的总开关默认关闭；启用单目＋IMU 无结构初始化后，先试动态 DRT-L/T（可加 VI-BA），失败后默认尝试静态回退。IMU 核作用于整个白化残差块，求解与边缘化一致。见 [FWAF-VID 配置](src/FW-VINS/config/FWAF-VID/README.md)与[预积分流程图](docs/v0.4/扑翼预积分流程.png)。 |
| 图像模糊下的地图定位与异步融合 | FW-VPS 实现地图匹配与几何门控，集成层以曝光时刻姿态补偿地面点，FW-UKF 按采集时刻融合水平位置和速度。v0.4 修正了复位、启动速度和纳秒排序。地图融合证据来自 [FGI 历史回放](docs/validation_v0.3.md)，独立模糊筛选和扑翼端到端融合仍待验证。 |
| 多源定位协同轻量化 | 已有 VIO 特征和后端频率预算、VPS 候选搜索预算与特征缓存、UKF 四维状态和有界队列。扑翼平台的全链资源分配、现场采集、精度与实时性评测仍待完成。 |

### FWAF-VID 正式节点八组消融

22 条序列 × 8 组 × 2 遍，共 **352 次** 1.0× 回放，全部通过输入、CUDA 与退出核验。
只运行单目＋IMU 的 FW-VINS。历史消融的改进二固定为动态 DRT-L＋VI-BA，关闭静态回退；改进三同时启用多帧 SVD 和 IMU Huber(1)，各组视觉均使用 Huber(1)。

| 指标 | 原生 → 全开 |
|---|---|
| 室外固定尺度 ATE | 12 条中 10 条两遍均下降；配对差中位数 −646.4 m |
| 室外拟合尺度落在 [0.5, 2] | 6/24 → 12/24 |
| 有效初始化交接与轨迹 | 42/44 → 40/44 |
| 共同稳态帧完整后端耗时 P95（序列中位数） | 44.15 → 70.97 ms |

室外改进一×三的 ATE 交互在 8 条序列两遍均有利、4 条两遍均不利。三a 和三b 同时切换，无法从这组实验分离贡献。
误差下降仍伴随尺度失准、交接失败和耗时增加，详见[报告与逐序列结果](docs/v0.4/中文实验报告.md)。

## 获取与构建

```bash
git clone https://github.com/yujiaran520/FW-VIG-FUSION.git
cd FW-VIG-FUSION
bash build_fw_vig_fusion.bash
source setup_fw_vig_fusion.bash
```

默认克隆 `main` 即可获得完整 v0.4 系统；也可用 `git clone --branch V0.4` 选择发布分支。

需要Ubuntu 22.04／ROS 2 Humble、CUDA OpenCV、同ABI的cv_bridge、Ceres、Eigen、GDAL／pyproj等。
构建脚本默认使用`ThirdParty/install`中的依赖；也可显式指定已准备的依赖前缀：

```bash
export FW_DEPENDENCY_PREFIX=/absolute/path/to/dependency/install
bash build_fw_vig_fusion.bash
source setup_fw_vig_fusion.bash
```

依赖、地图、ONNX权重与ORT运行库不随源码上传，也不自动安装或下载。
回环词袋`src/FW-VINS/support_files/brief_k10L6.bin`也不上传；未准备词袋仍可构建，启用回环前须按上游许可另行准备。
详见[依赖说明](ThirdParty/README.md)、[ONNX部署](src/FW-VPS/ONNX_BACKEND.md)。
不要用pip OpenCV替代CUDA构建。默认单编译任务；新构建位于`build/fw-vig-fusion`、
`install/fw-vig-fusion`和`log/fw-vig-fusion`，不复用旧版本的CMake缓存。

## 配置与启动

- 默认 FGI 配置：`src/fw_vig_fusion/config/fgi_vig_fusion.yaml`，与当前开发配置一致，默认 ONNX（512 点、`score`），需要单独准备模型、ORT CUDA、bag 元数据、有效地图及标定。用 `--backend classical` 可显式切换 AKAZE。
- FWAF模板：`src/fw_vig_fusion/config/fw_vig_fusion.yaml`，`profile.ready: false`，未验证时禁止直接启动。
- 相对路径基于`workspace_root`；完整参数见[VPS参数设置说明](src/fw_vig_fusion/config/VPS参数设置说明.md)。
- 私人地图凭据只由`MAPBOX_ACCESS_TOKEN`环境变量提供，发布配置为空，`download_approved: false`。
- 定位启动不播放bag或下载地图；查看器会显式回放已配置bag。缺少数据或地图时应报错，不以虚构定位替代。

```bash
python3 scripts/start_fw_vig_fusion.py
python3 scripts/show_fw_vps.py --backend onnx --with-fusion
python3 scripts/start_fw_vins.py src/FW-VINS/config/FWAF-VID/d435i_imu_mono.yaml --output results/new_run
ros2 run fw_vig_fusion prepare_map.py --plan
# 确认影像授权与配置后，才可另行使用--download。
```

GUI需要X11；空格暂停／继续、`a`显示匹配点、`s`截图、`q`退出。
UKF默认1秒重排等待未削减；VINS后台频率沿用其原YAML，VIO转发频率默认0（全量）。
仅融合水平位置与速度，不声称改善高度、姿态或3D ATE。

## 回归与发布范围

```bash
source setup_fw_vig_fusion.bash
python3 -m pytest src/fw_map/test src/FW-VPS/test src/fw_vig_fusion/test src/FW-UKF/test -q
colcon --log-base log/fw-vig-fusion test --base-paths src \
  --build-base build/fw-vig-fusion --install-base install/fw-vig-fusion \
  --packages-select fw_vins fw_loop_fusion fw_map fw_vps fw_ukf fw_vig_fusion
colcon test-result --test-result-base build/fw-vig-fusion
```

发布测试以合成元数据／bag／真值夹具运行，不要求下载本地飞行数据；部分原生安装入口测试要求先构建。
可选FP16工具依赖未安装时跳过对应测试。测试通过不等于轨迹精度或硬实时认证。
`src/FW-VPS/experiments`保留研究工具，但完整历史研究需要本地数据及冻结协议，不能在空仓库直接复现已完成的30轮。
`tools/compress_ros2_bags.py`是显式调用的无损存储工具，不属于定位启动路径。

源码发布包含[正式消融报告、图表和指标 CSV](docs/v0.4/中文实验报告.md)。飞行 bag、参考轨迹、原始日志、地图、依赖二进制和本地凭据留在开发工作区。
[`command.sh`](command.sh) 保留历版需求原文，是文本记录，运行入口见 [scripts](scripts/README.md)。

## 版本与迁移

|分支|定位|
|---|---|
|`V0`／`V0.1`|上游ROS 2与经典中点历史基线|
|`V0.2`|原平铺VINS结构，DRT-L/T＋第三方无结构VI-BA修正移植|
|[`V0.3`](https://github.com/yujiaran520/FW-VIG-FUSION/tree/V0.3)|FW-VINS＋FW-VPS＋FW-UKF 首次集成发布|
|`V0.4`／`main`|当前发布：扑翼 VIO 三项改进、正式全因子消融及融合时序修正|

GitHub仓库改名保留提交与分支身份，旧地址通常重定向，但仍应更新`origin`和自动化链接；
旧包名、绝对本地路径、已有构建缓存不会由GitHub自动迁移。详见[迁移步骤](docs/migration_v0.3.md)。

## 来源与许可

基于[HKUST VINS-Fusion](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion)及其ROS 2移植，
保留原版权和[GPL-3.0许可](LICENCE)。DRT、第三方无结构VI-BA修正移植、Sophus及相机模型的署名与许可随源码保留。
SuperPoint、LightGlue、ONNX Runtime保持原名称与许可，不因模块更名而改变；权重需另行核查分发授权。
