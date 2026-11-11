# FW-VIG-FUSION 系统集成

ROS包`fw_vig_fusion`集成FW-VINS、传统／ONNX FW-VPS、地图对齐和四维水平FW-UKF。
不接飞控、不使用 GNSS／真值、不做 2.5D 重建，默认关闭回环和 RViz。

## 配置

`config/fgi_vig_fusion.yaml`是当前默认FGI配置；`config/fw_vig_fusion.yaml`是禁止直接启动的扑翼待验证模板。
路径相对`workspace_root`。VPS按通用`common`、传统`classical`、深度`onnx`分组，
用`vps.backend`选择后端；[各参数设置依据](config/VPS参数设置说明.md)。

- `vins.config_file` 引用原 VINS YAML，集成启动不复制标定或调整原后端调度。
- `preprocessing` 从原 YAML 读取输入／输出相机参数，CUDA 去畸变左图由 VINS、VPS 共用。
- `vps.backend` 仅 `classical` 或 `onnx`；共享调度、搜索和质量门控。
- VPS唯一图像对齐方式为朝向／尺度／缓存，传统与深度均使用同一实现、同一确认门控；无策略切换开关。
- `vps.classical`保留共享参数配置位置；`alignment_*`设搜索软预算，`kernel_*`设模板与旋转门控。此处不指下述VINS坐标系对齐。
- `geometry` 将地表匹配点补偿到 IMU；高度是显式工程先验，并非在线高度估计。
- `alignment.mode: auto_motion` 仅用 VINS／VPS 运动拟合并冻结 SE(2)。
- `vins.ukf_input_frequency_hz: 0` 默认全量转发对齐 VIO，正值只节流 UKF 支路。
- `ukf` 只估计水平位置和速度，不融合高度或姿态；默认只使用 VIO 速度。
- `experiment` 指定可视化回放 bag 和活动窗口，不读取 GNSS 或修改采集时间戳。

地图必须有效且授权可用。主配置不含凭据；使用 `MAPBOX_ACCESS_TOKEN` 环境变量。
运行入口不下载地图；需要时单独使用 `prepare_map.py --plan`／授权后的 `--download`。

## 使用

```bash
bash build_fw_vig_fusion.bash
source setup_fw_vig_fusion.bash
python3 scripts/start_fw_vig_fusion.py --backend classical
python3 scripts/show_fw_vps.py --backend onnx --with-fusion
```

也可直接使用`ros2 launch fw_vig_fusion fw_vig_fusion.launch.py`。

第一条启动命令只启动节点；可视化命令会显式播放配置中的 bag。
VINS 原输出已存在时，普通启动拒绝覆盖；融合查看器使用新目录隔离输出。
轨迹记录保留原消息时间，仅用于运行观测；不包含录屏或精度评估。

运行节点位于包内 `scripts/`，并由 CMake 安装，不属于已移除的根目录实验工具。
主启动及查看器实现在 `fw_vig_fusion/runtime.py`、`viewer.py`、`fw_vins_launcher.py`。
