# FW-VINS

FW-VIG-FUSION的视觉惯性模块，ROS包名`fw_vins`，可执行文件`fw_vins_node`，
核心类`FwVinsEstimator`。源码位于`fw_vins/`，数据集配置位于`config/`。

```bash
# 在工作区根目录执行
bash build_fw_vig_fusion.bash
source setup_fw_vig_fusion.bash
python3 scripts/start_fw_vins.py \
  src/FW-VINS/config/FWAF-VID/d435i_imu_mono.yaml --output results/new_run
```

该入口隔离输出，按配置决定是否启动`fw_loop_fusion_node`，不播放bag或启动RViz。
也可直接执行`ros2 run fw_vins fw_vins_node /absolute/path/config.yaml`，但必须自行保护已有输出。

命名重构不调整传感器值、标定、时间戳、后端频率、初始化／预积分模型或验收门槛。
默认关闭扑翼扩展、无结构初始化和回环；配置与原理见：

- [FWAF-VID配置](config/FWAF-VID/README.md)
- [FGI Masala配置](config/FGI_Masala/README.md)
- [初始化](fw_vins/docs/structureless_initialization.md)
- [扑翼预积分](fw_vins/docs/flapping_preintegration.md)
- [可选回环](fw_loop_fusion/docs/loop_configuration.md)

`camera_models`保留上游相机模型；`fw_global_fusion`为上游独立GNSS融合组件，
不进入默认构建或FW-VIG-FUSION定位链路。

## 来源与许可证

FW-VINS基于 [VINS-Fusion](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion)、
[ROS2移植](https://github.com/zinuok/VINS-Fusion-ROS2) 及CUDA相关移植，保留原作者署名。
视觉惯性与相关上游代码遵循 [GPLv3](LICENCE)；新增初始化依赖的来源和许可证在
`fw_vins/third_party/`中保留。重命名不替代原始著作权或为第三方资源提供额外授权。
