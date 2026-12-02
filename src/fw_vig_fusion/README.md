# FW-VIG-FUSION 系统集成

ROS包`fw_vig_fusion`集成FW-VINS、传统／ONNX FW-VPS、地图对齐和四维水平FW-UKF。
不接飞控、不使用 GNSS／真值、不做 2.5D 重建，默认关闭回环和 RViz。

## 配置

`config/fgi_vig_fusion.yaml` 是当前默认 FGI 配置，使用 ONNX 后端；
`config/fw_vig_fusion.yaml` 是禁止直接启动的扑翼待验证模板。
路径相对`workspace_root`。VPS按通用`common`、传统`classical`、深度`onnx`分组，
用`vps.backend`选择后端；[各参数设置依据](config/VPS参数设置说明.md)。

- `vins.config_file` 引用原 VINS YAML，集成启动不复制标定或调整原后端调度。
- `preprocessing` 从原 YAML 读取输入／输出相机参数，CUDA 去畸变左图由 VINS、VPS 共用。
- `vps.backend` 仅 `classical` 或 `onnx`；共享调度、搜索和质量门控。
- VPS唯一图像对齐方式为朝向／尺度／缓存，传统与深度均使用同一实现、同一确认门控；无策略切换开关。
- 共享参数放在 `vps.common`；`search` 映射到节点 `alignment_*`（VPS 搜索），`template` 映射到 `kernel_*`。旧版平铺参数仅用于兼容。
- `geometry` 将地表匹配点补偿到 IMU：在图像采集时刻配准 VIO 位姿，旋转相机射线和杆臂，用平地／标称高度求地面交点。高度是显式工程先验；此处没有在线高度估计或独立的图像模糊筛选。
- `alignment.mode: auto_motion` 仅用 VINS／VPS 运动拟合并冻结 SE(2)。
- `vins.ukf_input_frequency_hz: 0` 默认全量转发对齐 VIO，正值只节流 UKF 支路。
- `ukf` 只估计水平位置和速度；默认使用 VIO 速度及 VPS 位置。`measurement_delay_s` 为有限重排等待，`max_queue_size` 限制缓存；迟到观测不逆向回滚。
- `experiment` 指定可视化回放 bag 和活动窗口，不读取 GNSS 或修改采集时间戳。

地图必须有效且授权可用。主配置不含凭据；使用 `MAPBOX_ACCESS_TOKEN` 环境变量。
运行入口不下载地图；需要时单独使用 `prepare_map.py --plan`／授权后的 `--download`。

## 使用

```bash
bash build_fw_vig_fusion.bash
source setup_fw_vig_fusion.bash
ros2 launch fw_vig_fusion fw_vig_fusion.launch.py backend:=classical
python3 -m fw_vig_fusion.viewer --backend onnx --with-fusion
```

省略 `backend:=` 时沿用所选主配置。单独运行 FW-VINS 并覆盖改进参数见
[FWAF-VID 配置说明](../FW-VINS/config/FWAF-VID/README.md)。

`ros2 launch` 只启动节点；可视化命令会显式播放配置中的 bag。自定义 `--start`／`--end` 只调整回放范围，VPS 仍受已配置巡航段约束；融合查看器从 0 秒为 VINS 初始化。
VINS 原输出 `vio.csv` 非空时，普通启动默认拒绝覆盖；融合查看器使用新目录隔离输出。
轨迹记录区分 `stamp_ns`（消息时刻）、`receipt_ros_s`（接收时 ROS 钟）和 `receipt_wall_ns`（接收壁钟）。回放结束后若 `/clock` 已停止，等待墙钟不能排空仍未达到重排边界的 UKF 队列。

运行节点位于包内 `scripts/`，并由 CMake 安装，不属于已移除的根目录实验工具。
主启动及查看器实现在 `fw_vig_fusion/runtime.py`、`viewer.py`、`fw_vins_launcher.py`。
各模块数据流和实验适用范围见 [改进目标与进度](../../改进目标与进度.md)。
