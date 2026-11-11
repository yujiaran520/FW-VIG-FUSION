# 回环开关、外部参数与兼容GPU加速

## 结论与入口

六份`config/FWAF-VID/*_imu_*o.yaml`的独立“回环模块”区提供8项日常控制，
其余19项沿用`src/loop_options.h`的默认值。
这是配置界面精简，不是检测/验收/图优化策略修改；原标定、噪声、D435i4g候选、
CUAV六个0与两项改进的默认关闭状态不变，回环和两个回环GPU开关也仍默认0。

```yaml
loop_closure_enabled: 0              # 需通过启动器或手动启动回环进程
loop_vocabulary_file: "../../support_files/brief_k10L6.bin"
loop_brief_pattern_file: "../../support_files/brief_pattern.yml"
loop_vins_topic_prefix: ""           # 本项目VIO发布无命名空间前缀
loop_diagnostics: 1                 # 诊断有开销
loop_gpu_brief: 0                   # 与VIO前端use_gpu独立
loop_gpu_matching: 0
loop_solver_time_s: 0.0             # 0=原无时限；正数=图优化Ceres软预算
```

保留资源路径与话题前缀是部署需要，不能像数值默认值一样直接删掉：代码的历史缺省为
`enabled=true`、`diagnostics=false`、`vins_topic_prefix="/fw_vins_estimator"`，而当前主配置分别
是0、1和空字符串。直接省略这些字段会改变节点启动、诊断或订阅行为。
检索分数、关键帧排除、FAST/Hamming、PnP门槛与图优化迭代/鲁棒核仅移出日常YAML，
没有降低、取消或重新调优。完整默认值仍在下文留档。

旧27项完整配置和`VINS_CONFIG_OVERRIDE`显式高级覆盖继续兼容，未知/重复键与非法值仍报错。
`readOptions`每次构造新的`Options`，省略字段不会继承上一次高级覆盖。

**开关不能自行创建ROS进程。**`fw_vins_node`仍仅运行局部VIO；需要同时启动读取同一配置的
`fw_loop_fusion_node`。配置为0时新回环节点在加载词袋/创建订阅之前正常退出。没有新字段的旧配置
仍保持历史行为：显式启动回环进程即开启、CPU描述子/匹配、`/fw_vins_estimator`输入命名空间。
旧安装和历史冻结二进制不支持新字段，必须使用新构建节点。

当前前端发布`/odometry`、`/keyframe_pose`等，因此六配置设空前缀。
话题前缀由`loop_vins_topic_prefix`配置；`loop_diagnostics`控制输出目录内的诊断日志。

## 使用

在工作区根目录构建：

```bash
bash build_fw_vig_fusion.bash
source setup_fw_vig_fusion.bash
```

本机为Orin，CUDA计算能力8.7；CMake参数`LOOP_CUDA_ARCHITECTURES=87`，其他设备必须替换。
`LOOP_ENABLE_CUDA=OFF`用于CPU-only构建；开启GPU参数但没有编译CUDA或没有GPU，会明确报错，
不会静默退回CPU。CMake直接调用时可使用同名`-D`选项。

编辑所选主配置或用明确的覆盖文件，例如：

```yaml
# /tmp/opencode/my_loop_override.yaml
loop_closure_enabled: 1
loop_gpu_brief: 0
loop_gpu_matching: 1
```

统一启动入口根据最终生效的配置决定是否创建回环进程，不启动RViz或bag，不重试失败：

```bash
VINS_CONFIG_OVERRIDE=/tmp/opencode/my_loop_override.yaml \
python3 scripts/start_fw_vins.py \
  src/FW-VINS/config/FWAF-VID/d435i_imu_mono.yaml \
  --output results/my_loop_run
```

输出目录须新建或为空。入口保留标定矩阵文本，覆盖文件最后生效，资源/相机路径按原主配置目录
解析成绝对路径，生成`effective_config.yaml`与两节点日志。`--dry-run`只生成配置与命令、不启动ROS。
Ctrl+C结束两节点；可用`--vins-binary`／`--loop-binary`显式指定其他安装。

手动启动时，两个节点都应接收同一份配置。统一启动器在未配置开关时也不会创建回环进程。

## 词袋与GPU边界

默认文件为`../../support_files/brief_k10L6.bin`和`../../support_files/brief_pattern.yml`，
相对**当前传入的配置文件所在目录**；绝对路径也可。空字符串使用ROS包安装位置的资源。
复制配置到别处时必须修正路径；统一入口已处理。

- 继续使用原256-bit DVision BRIEF、原采样模式与DBoW2词袋，**没有改用CUDA ORB**。
- `loop_gpu_brief`：CUDA执行256组像素位比较，CPU保留原9×9/σ=2高斯平滑，避免平滑舍入
  改变词袋描述子。FAST检测、描述子bitset打包/解包仍为CPU。
- `loop_gpu_matching`：CUDA执行全量Hamming最近邻匹配，距离相等时取最早下标，保持原行为。
- 图像传输、GPU内存分配、描述子打包/解包的耗时均计入微基准；它不是只计核函数耗时。
- DBoW2建库/检索、PnP-RANSAC、Ceres位姿图仍为CPU。前端`use_gpu`不会控制这两个开关。
- GPU加速不会降低几何验收门槛、改善VIO尺度，也不能保证产生闭环或提高精度。

## 完整默认值参考：来源、单位、范围与依赖

下表为兼容/高级选项参考，日常无需逐项填写。数值默认继承修改前当前上游实现；新增开关/路径/日志/软预算
属于工程控制项，不是论文最优值。归一化PnP门槛默认仍`10/460`，没有因为本机焦距不同擅自改动。

| 参数（`loop_`前缀） | 默认 | 单位、范围、依赖 |
|---|---:|---|
| `closure_enabled` | 六配置0；缺省1 | 0/1；独立进程开关，不能自动启动节点 |
| `vocabulary_file` | 主配置相对路径 | 字符串，BRIEF二进制词袋；空值用安装资源 |
| `brief_pattern_file` | 主配置相对路径 | 字符串，四组256个采样偏移；必须与训练词袋匹配，不能仅凭可读性认证匹配 |
| `vins_topic_prefix` | 六配置空；缺省`/fw_vins_estimator` | 字符串，空或绝对命名空间、不以`/`结束；环境覆盖优先 |
| `diagnostics` | 六配置1；缺省0 | 0/1；默认输出到`output_path`，目录必须可写，有开销 |
| `gpu_brief` / `gpu_matching` | 0 / 0 | 0/1；须编译CUDA且有可用GPU，分别独立 |
| `skip_first_keyframes` | 10 | 整数[0,100000]；启动丢弃的VIO关键帧数 |
| `skip_keyframes` | 0 | 整数[0,100000]；每处理一帧再跳N个输入关键帧 |
| `skip_distance_m` | 0 | 米≥0；相对上次处理帧估计位移严格大于门槛才处理 |
| `query_results` | 4 | 整数[2,100]；当前验收逻辑需要第二个高分候选 |
| `temporal_exclusion` | 50 | 整数[0,100000]；排除最近N个入库关键帧，不是秒/输入图像帧 |
| `min_keyframe_index` | 50 | 整数[0,100000]；索引须严格大于门槛 |
| `best_score` / `secondary_score` | 0.05 / 0.015 | 无单位；`0≤secondary<best≤1`；最高与至少另一个候选须严格超门槛 |
| `fast_threshold` | 20 | 整数[1,255]；FAST像素强度差门槛 |
| `hamming_threshold` | 80 | bit，整数[1,128]；距离须严格小于门槛，保留原CPU搜索128初始上界 |
| `min_matches` | 25 | 整数[4,100000]；匹配和PnP内点均严格大于，默认至少26 |
| `pnp_iterations` | 100 | 整数[1,10000]；RANSAC迭代上限 |
| `pnp_reprojection_threshold` | 10/460 | 归一化成像平面，>0；不是FWAF相机10像素；本机OpenCV4.8直接使用 |
| `pnp_confidence` | 0.99 | (0,1)；RANSAC置信参数，不是闭环正确率 |
| `max_yaw_deg` | 30 | 度(0,180]；相对偏航绝对值须严格小于 |
| `max_translation_m` | 20 | 米>0；相对平移须严格小于，依赖VIO尺度 |
| `optimization_interval_s` | 2 | 秒(0,60]；检查图优化队列间隔，不保证固定端到端延迟 |
| `solver_iterations` | 5 | 整数[1,1000]；位姿图Ceres迭代上限 |
| `solver_time_s` | 0 | 秒≥0；0不设时间上限，正数为Ceres软预算 |
| `graph_huber_delta` | 0.1 | >0；混合米/度图残差的工程鲁棒核尺度，不是像素噪声 |

共享旧参数仍位于“通用配置”：`image0_topic`/`cam0_calib`/`imu`指定图像、相机模型与4DoF或6DoF；
`output_path`指定在线轨迹/日志目录；`pose_graph_save_path`与`load_previous_pose_graph`控制历史图加载；
`save_image`控制匹配图和图像保存（默认0，更多内存/CPU开销）。空图实验须`load_previous_pose_graph: 0`。
IMU模式为4DoF图优化，非IMU模式沿用6DoF；这里未新增GPU图优化。

配置解析拒绝重复、未知`loop_*`键、非法类型和范围；资源缺失/空文件及模式数组长度错误提前报错。
加载自定义词袋并不意味着其训练描述子与模式已认证一致。

## 诊断边界

六份主配置保留回环/GPU默认0，按需手动开启。GPU性能依赖特征数量、搬运与并发负载，
单核微基准不代表整个回环节点的吞吐或精度。

`loop_events.csv`保留原五列并追加词袋分数、检索数量、BRIEF匹配数、PnP内点、相对偏航/平移与
分阶段耗时。拒绝原因包括`minimum_index_gate`、`no_retrieval`、`best_score_gate`、
`secondary_score_gate`、`insufficient_brief_matches`、`insufficient_pnp_inliers`、`yaw_gate`、
`translation_gate`；接受为`accepted`。没有运行的阶段数值0表示未执行，不能当作零耗时/零物理误差。
`loop_frame.csv`记录整帧耗时/队列；`loop_optimizations.csv`和最终图导出沿用原评测形式。
不能通过单纯降低门槛把“有闭环”当成更准确。
