# FW-VPS：SuperPoint + LightGlue ONNX Runtime CUDA

FGI 集成配置使用 `vps.backend: onnx`。ROS 启动可用 `backend:=onnx`，查看器可用
`--backend onnx`，也可用对应的 `classical` 值显式切换。
实现位于共享 `fw_vps_node.py`，不依赖 PyTorch、Python LightGlue、Python ORT 或 PyCUDA。

## 部署与使用

本机依赖是 `ThirdParty/supervins_onnx/` 下的独立副本，不引用其他工作区的运行安装。
保留模型、运行库的来源与许可证；源码发布不自动携带本地二进制依赖。

```bash
bash build_fw_vig_fusion.bash
source setup_fw_vig_fusion.bash
ros2 launch fw_vig_fusion fw_vig_fusion.launch.py backend:=onnx
python3 -m fw_vig_fusion.viewer --backend onnx --with-fusion
```

第一条启动不播放 bag；查看器会显式回放已配置数据。地图必须合法、未过期，启动不下载。
桥接库为 `install/fw-vig-fusion/fw_vps/lib/libfw_vps_onnx.so`，链接工作区的 ORT CUDA。
缺少 ORT 头文件时可仅构建传统后端；显式请求 ONNX 会失败，不替换为 AKAZE 或 CPU-only 推理。
ORT 可以将形状／控制算子分配给 CPU。

## 约定与限制

- 共享 CUDA 去畸变图像、调度、搜索、MAGSAC、独立内点与几何门控、确认与跳变检查。
- LightGlue 分数阈值不等同 Lowe ratio；两种后端都只使用共享朝向／尺度／缓存对齐，不再保留旧粗筛搜索分支。
- FGI 配置中内部图像长边最多 1024、每侧最多 512 点；大地图全图覆盖不等同传统的 16000 点。
- `vps.onnx.onnx_keypoint_selection`默认`score`，保留原高分截断；可选`grid`从
  `onnx_selection_pool_size`候选池中按`onnx_grid_rows`×`onnx_grid_cols`轮流选点。
  当前验证采用固定1024候选池、6×8网格和768／512点预算；均匀选择在LightGlue前完成，
  计入提特征耗时，不改变SuperPoint／LightGlue权重、FP32精度或最终质量门槛。
- 第二步可选`onnx_tracking_enabled`（默认false）：稳定确认后，在真实模板上以
  SuperPoint描述子的双向最近邻＋L2距离比／余弦下限尝试轻量直接匹配；仍执行原MAGSAC、
  双坐标几何、旋转与双曝光确认，并要求更严格的已有强跟踪门槛。失败同曝光回LightGlue；
  外部确认拒绝则下一曝光回LightGlue。`onnx_tracking_refresh_s`限制两次已确认LightGlue
  之间的时间，轻量结果不能续期，原周期审计不取消。不涉及光流累积、VINS或FP16。
- 第三步FP16通过独立派生ONNX文件验证，不改原模型和桥接库。保持FP32外部I/O，
  内部Conv／MatMul／MultiHeadAttention采用FP16，归一化与打分等敏感算子保留FP32。
  这不是纯FP16或TensorRT。精度选项由两个模型路径决定，不由点数决定，不自动修改FGI配置；
  独立CUDA profile必须确认真实半精度算子，完整研究再检查位置一致性与覆盖，不能只比较文件大小。
- 缩放坐标按实际尺寸和像素中心还原；LightGlue 坐标在各自原图尺寸中归一化。
- 少于 256 点的兼容填充不计入有效对应点；重复或越界索引不能计为独立内点。
- 局部核重提特征，多个搜索阶段共享 ORT 会话，不重复加载 GPU 模型。
- 默认每会话 512MiB arena 上限，不是两会话、工作空间与 VINS 合计显存保证。
- 推理同步执行并复制输出，返回数组不引用释放的 ORT 缓冲区。
- 发布协方差的内点率加权是工程启发式，不是正确定位概率。

接口回归不证明航拍—卫星召回、持续 1Hz、并发稳定性或精度提升。
该模块不实现论文 15 维 UKF 或 2.5D 重建，也不使用 GNSS／真值。

有预算的冷启动朝向／尺度、精确键控缓存及连续曝光确认现在是两个后端的唯一共享路径。
实现见 [`alignment.py`](src/fw_vps/alignment.py)；当前参数见
[VPS 参数设置说明](../fw_vig_fusion/config/VPS参数设置说明.md)。

独立实时查看（不启动VINS／UKF，不修改主配置）：

```bash
python3 -m fw_vig_fusion.viewer --backend onnx --full-sequence --no-auto-pause
```

全序列从0秒回放，仅原40–350秒巡航窗口执行匹配，起降段只显示左图。
共享CUDA去畸变、20内点／30%及连续曝光位置／朝向确认仍有效；
900ms是搜索软预算，不保证全链路1Hz。空格暂停／继续，Q或ESC关闭。

传统AKAZE仅需改用`--backend classical`；不存在旧搜索或独立实验确认开关。
批次用`--auto-close-after 3`在播放结束后自动关闭，不影响默认交互模式。
