# FW-VPS

FW-VIG-FUSION的地图匹配模块，ROS包`fw_vps`，节点`fw_vps_node.py`，核心类`FwVpsNode`。
支持 AKAZE／Hamming 与 SuperPoint／LightGlue ONNX Runtime CUDA。
两种后端共享最新帧调度、重复曝光抑制、搜索策略、独立内点／几何门控、连续确认和跳变检查。

匹配只处理相机图像的内部副本，不修改传感器消息或采集时间戳。
仅发布通过门控的地表位置，搜索预测不会当作定位输出。
唯一图像对齐流程为`orientation_scale_cache`：有预算的粗朝向搜索、按需尺度搜索、
精确键控的模板／查询特征缓存，连续曝光确认后进入局部跟踪。
传统与深度后端只替换特征／对应算子，不再选择其他搜索方法或使用VIO／UKF引导恢复。
默认900ms／最多3假设是软预算，不保证整帧或端到端1Hz。

输出 `~/fix/local_xy`（`PointStamped`）、`~/fix/odometry`（`Odometry`），坐标单位为米。
参考图必须为有效米制投影 GeoTIFF；Web Mercator 不能直接作为局部地面米坐标。

FGI集成配置位于`src/fw_vig_fusion/config/fgi_vig_fusion.yaml`；同目录`fw_vig_fusion.yaml`仅为扑翼待验证模板。
VPS按通用`common`、传统`classical`、深度`onnx`分组，参数理由见同目录`VPS参数设置说明.md`；构建和启动见工作区README。
CUDA 请求失败会明确报错，不静默切换 CPU。不要安装 pip OpenCV wheel 覆盖本机 CUDA 构建。

ONNX 依赖、坐标约定和限制见 [ONNX_BACKEND.md](ONNX_BACKEND.md)。
单包启动可使用 `ros2 launch fw_vps fw_vps.launch.py ref_tile_path:=/absolute/path/map.tif`；
单包和集成使用同一对齐实现与双曝光确认；正式实验仍应使用主配置中的标定／高度／活动窗口。
