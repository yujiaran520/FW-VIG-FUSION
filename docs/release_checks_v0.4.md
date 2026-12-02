# v0.4 源码发布检查

- 在发布仓库使用独立构建／安装目录，复用现有 ROS 2 Humble、OpenCV 4.8 CUDA、Ceres、cv_bridge 和 ONNX Runtime CUDA 依赖。`camera_models`、`fw_vins`、`fw_loop_fusion`、`fw_map`、`fw_vps`、`fw_ukf`、`fw_vig_fusion` 共 7 包构建成功。可选上游 `fw_global_fusion` 未纳入默认构建。
- 从本次安装加载 ROS 包，Python 回归 339 项通过、4 项可选 FP16 工具测试跳过。六包 Colcon 回归汇总 268 项、0 错误、0 失败；两种计数含重叠，不相加。
- [`tools/check_release.py`](../tools/check_release.py) 检查同步源码、配置、发布内容及 Markdown。无数据测试沿用合成夹具；FGI 标定夹具保留原字节。`command.sh` 与桌面源文件逐字节一致。
- [正式八组实验](v0.4/中文实验报告.md)使用发布前开发工作区的正式节点。上述构建／回归为独立发布检查，未重复回放飞行数据或下载地图。
