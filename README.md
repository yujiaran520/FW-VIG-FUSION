# FW-VIG-FUSION v0.3

**视觉惯性／视觉地图定位融合系统 · ROS 2 Humble · CUDA**

[V0.3源码](https://github.com/yujiaran520/FW-VIG-FUSION/tree/V0.3) · [更新记录](CHANGELOG.md) · [版本说明](docs/v0.3.md) · [迁移说明](docs/migration_v0.3.md)

**默认`main`分支现已包含完整v0.3代码，与`V0.3`发布分支同步，不再只是旧代码上的导航页。**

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

## v0.3的重点

- 完成模块、ROS包、可执行文件和公共类名称重构；旧启动脚本与旧包名不提供混用别名。
- FW-VPS传统／ONNX共用朝向／尺度／精确缓存、几何门控及双曝光确认；启动不自动下载地图。
- ONNX支持score／grid点数选择与可选轻量匹配；FP16通过独立派生模型研究，原FP32不覆盖。
- VINS预测辅助VPS为可选功能，默认关闭；只接受地图系已对齐VINS，不使用UKF反馈引导。
- 配置保持`vps.common`／`vps.classical`／`vps.onnx`分组，FGI与未验证FWAF模板隔离。
- 完整系统验证保留未融合、仅初始化、晚锁定、覆盖不足及误差退化，不以“有匹配确认”代替持续融合成功。

### 已完成研究，不等于默认配置全面达标

五条FGI原始序列 × 三档score点数 × 两次反序重复，共30次完整1.0×回放；使用原FP32模型、CUDA单目＋IMU、默认UKF，无GNSS输入。

|点数|持续融合次数／10|VPS计算均值／P95 ms|相对1024均值变化|
|---|---:|---:|---:|
|1024|7|702.1／873.8|基准|
|768|8|659.7／856.7|−6.04%|
|512|5|491.7／724.0|−29.97%|

768是该研究的折中候选，**未自动改为部署默认**。发布配置保持传统后端、512点score、原FP32路径，
预测与轻量匹配关闭；研究中的ONNX参数由各运行协议显式选择。
60_4六次全部未融合；512在80_2两次均未融合。
20次持续融合中13次绝对RMSE改善，但**全部20次10秒相对位移RMSE变差**。
两次重复仍是同五次飞行，不能视为30次独立飞行；共享GPU与异步取帧限制点数的单因素因果解释。
详细共同窗结果、冷启动及资源边界见[验证摘要](docs/validation_v0.3.md)。

## 获取与构建

```bash
git clone https://github.com/yujiaran520/FW-VIG-FUSION.git
cd FW-VIG-FUSION
bash build_fw_vig_fusion.bash
source setup_fw_vig_fusion.bash
```

默认克隆`main`即可获得完整v0.3系统；也可在克隆时显式添加`--branch V0.3`选择发布分支。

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

- 默认模板：`src/fw_vig_fusion/config/fgi_vig_fusion.yaml`，使用者自行准备其引用的bag元数据、有效地图及标定。
- FWAF模板：`src/fw_vig_fusion/config/fw_vig_fusion.yaml`，`profile.ready: false`，未验证时禁止直接启动。
- 相对路径基于`workspace_root`；完整参数见[VPS参数设置说明](src/fw_vig_fusion/config/VPS参数设置说明.md)。
- 私人地图凭据只由`MAPBOX_ACCESS_TOKEN`环境变量提供，发布配置为空，`download_approved: false`。
- 定位启动不播放bag或下载地图；查看器会显式回放已配置bag。缺少数据或地图时应报错，不以虚构定位替代。

```bash
python3 scripts/start_fw_vig_fusion.py
python3 scripts/show_fw_vps.py --backend onnx --with-fusion
python3 scripts/start_fw_vins.py path/to/vins.yaml --output results/new_run
ros2 run fw_vig_fusion prepare_map.py --plan
# 确认影像授权与配置后，才可另行使用--download。
```

仅在需要时显式选择`--backend onnx`。GUI需要X11；空格暂停／继续、`a`显示匹配点、`s`截图、`q`退出。
UKF默认1秒重排等待未削减；VINS后台频率沿用其原YAML，VIO转发频率默认0（全量）。
仅融合水平位置与速度，不声称改善高度、姿态或3D ATE。

## 回归与发布范围

```bash
source setup_fw_vig_fusion.bash
TMPDIR=/tmp python3 -m pytest src/fw_map/test src/FW-VPS/test src/fw_vig_fusion/test src/FW-UKF/test -q
colcon --log-base log/fw-vig-fusion test --base-paths src \
  --build-base build/fw-vig-fusion --install-base install/fw-vig-fusion \
  --packages-select fw_vins fw_loop_fusion fw_map fw_vps fw_ukf fw_vig_fusion
colcon test-result --test-result-base build/fw-vig-fusion
```

发布测试以合成元数据／bag／真值夹具运行，不要求下载本地飞行数据；部分原生安装入口测试要求先构建。
可选FP16工具依赖未安装时跳过对应测试。测试通过不等于轨迹精度或硬实时认证。
`src/FW-VPS/experiments`保留研究工具，但完整历史研究需要本地数据及冻结协议，不能在空仓库直接复现已完成的30轮。
`tools/compress_ros2_bags.py`是显式调用的无损存储工具，不属于定位启动路径。

源码发布不包含bag、GT、地图缓存、研究原始结果、编译产物、嵌套`.git`或私人凭据。
这些排除针对V0.3当前跟踪树，不清除旧提交中的既有对象，也不重写历史分支。
本地研究和历史证据仍保留在原开发工作区，未因仓库改名移动或重写。

## 版本与迁移

|分支|定位|
|---|---|
|`V0`／`V0.1`|上游ROS 2与经典中点历史基线|
|`V0.2`|原平铺VINS结构，DRT-L/T＋第三方无结构VI-BA修正移植|
|**`V0.3`**|**当前集成系统：FW-VINS＋FW-VPS＋FW-UKF，重构后目录与入口**|
|**`main`**|**默认完整源码入口，当前与V0.3同步，直接克隆即可获取v0.3系统**|

GitHub仓库改名保留提交与分支身份，旧地址通常重定向，但仍应更新`origin`和自动化链接；
旧包名、绝对本地路径、已有构建缓存不会由GitHub自动迁移。详见[迁移步骤](docs/migration_v0.3.md)。

## 来源与许可

基于[HKUST VINS-Fusion](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion)及其ROS 2移植，
保留原版权和[GPL-3.0许可](LICENCE)。DRT、第三方无结构VI-BA修正移植、Sophus及相机模型的署名与许可随源码保留。
SuperPoint、LightGlue、ONNX Runtime保持原名称与许可，不因模块更名而改变；权重需另行核查分发授权。
