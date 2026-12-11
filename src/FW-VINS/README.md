# FW-VINS

FW-VIG-FUSION的视觉惯性模块，ROS包名`fw_vins`，可执行文件`fw_vins_node`，
核心类`FwVinsEstimator`。源码位于`fw_vins/`，数据集配置位于`config/`。

```bash
# 在工作区根目录执行
bash build_fw_vig_fusion.bash
source setup_fw_vig_fusion.bash
python3 -m fw_vig_fusion.fw_vins_launcher \
  src/FW-VINS/config/FWAF-VID/d435i_imu_mono.yaml --output results/new_run
```

该入口隔离输出，按配置决定是否启动`fw_loop_fusion_node`，不播放bag或启动RViz。
也可直接执行 `ros2 run fw_vins fw_vins_node /absolute/path/config.yaml`；此时需自行创建可写的
`output_path` 并保护已有输出。`config/kitti_raw/` 需要预先发布矫正后的双目灰度图，
话题默认与 `config/kitti_odom/` 相同（`/leftImage`、`/rightImage`）。

FWAF-VID 配置默认关闭扑翼预积分、无结构初始化、滑窗后端改进（3a 多帧 SVD 深度初值、
3b 残差核加权）和回环。单目＋IMU 启用无结构初始化后，动态失败才尝试默认开启的静态回退。配置与原理见：

- [FWAF-VID配置](config/FWAF-VID/README.md)
- [FGI Masala配置](config/FGI_Masala/README.md)
- [改进二：动态 DRT／可选 VI-BA，失败后同次尝试静态回退](fw_vins/docs/structureless_initialization.md)
- [扑翼预积分](fw_vins/docs/flapping_preintegration.md)
- [可选回环](fw_loop_fusion/docs/loop_configuration.md)

对应目标图中的研究一：噪声与预积分、鲁棒初始化、滑窗稳健优化；以及研究三的一部分：
`max_cnt`／`min_dist` 控制跟踪点，`freq` 控制后端入帧，`WINDOW_SIZE` 为编译期滑窗参数。
`max_solver_time` 是单次 Ceres 求解的秒级软上限，不能换算为整帧频率。
回放证据和仍待验证的目标见 [改进目标与进度](../../改进目标与进度.md)。

播放 bag 无须安装相机驱动。使用 RealSense 实机采集时，可通过
[`realsense_install.sh`](realsense_install.sh) 安装 ROS 2 Humble 的相机驱动；
驱动采用自身的 `rs_launch.py`，传感器话题和标定须与所选 FW-VINS 配置对应。

`camera_models`保留上游相机模型；`fw_global_fusion`为上游独立GNSS融合组件，
不进入默认构建或FW-VIG-FUSION定位链路。

## 来源与许可证

FW-VINS基于 [VINS-Fusion](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion)、
[ROS2移植](https://github.com/zinuok/VINS-Fusion-ROS2) 及CUDA相关移植，保留原作者署名。
视觉惯性与相关上游代码遵循 [GPLv3](LICENCE)；新增初始化依赖的来源和许可证在
`fw_vins/third_party/`中保留。重命名不替代原始著作权或为第三方资源提供额外授权。
