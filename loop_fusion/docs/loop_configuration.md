# 回环开关、外部参数与兼容GPU加速

## 结论与入口

六份`config/FWAF-VID/*_imu_*o.yaml`均已直接加入独立“回环模块”区，27个参数相同，
原标定、噪声、D435i4g候选、CUAV六个0与两项改进的默认关闭状态不变。

```yaml
loop_closure_enabled: 1
loop_gpu_brief: 0
loop_gpu_matching: 0
loop_vins_topic_prefix: ""
```

**开关不能自行创建ROS进程。**`vins_node`仍仅运行局部VIO；需要同时启动读取同一配置的
`loop_fusion_node`。配置为0时新回环节点在加载词袋/创建订阅之前正常退出。没有新字段的旧配置
仍保持历史行为：显式启动回环进程即开启、CPU描述子/匹配、`/vins_estimator`输入命名空间。
旧安装和历史冻结二进制不支持新字段，必须使用新构建节点。

当前前端发布`/odometry`、`/keyframe_pose`等，因此六配置设空前缀；
`FW_LOOP_VINS_TOPIC_PREFIX`环境变量仍可最后覆盖。`FW_LOOP_EVALUATION_DIR`指定诊断目录，
优先于`loop_diagnostics`：即使后者为0，显式环境目录仍启用记录。

## 使用

在仓库根目录构建并安装到`install/loop_fusion`；不覆盖原开发工作区的安装或历史实验：

```bash
bash scripts/build_loop_options.bash -DCMAKE_CUDA_ARCHITECTURES=87
source setup_vins.bash
source install/loop_fusion/share/loop_fusion/local_setup.bash
```

原测试设备为Orin，CUDA计算能力8.7；示例显式设87，其他设备必须替换，不作为通用默认值。
`LOOP_ENABLE_CUDA=OFF`用于CPU-only构建；开启GPU参数但没有编译CUDA或没有GPU，会明确报错，
不会静默退回CPU。CMake直接调用时可使用同名`-D`选项。

编辑所选主配置或用明确的覆盖文件，例如：

```yaml
# /absolute/path/my_loop_override.yaml
loop_closure_enabled: 1
loop_gpu_brief: 0
loop_gpu_matching: 1
```

统一启动入口根据最终生效的配置决定是否创建回环进程，不启动RViz或bag，不重试失败：

```bash
VINS_CONFIG_OVERRIDE=/absolute/path/my_loop_override.yaml \
python3 scripts/run_vins_with_loop.py \
  config/FWAF-VID/d435i_imu_mono.yaml \
  --vins-binary install/initialization/vins/lib/vins/vins_node \
  --loop-binary install/loop_fusion/lib/loop_fusion/loop_fusion_node \
  --output results/my_loop_run
```

输出目录须新建或为空。入口保留标定矩阵文本，覆盖文件最后生效，资源/相机路径按原主配置目录
解析成绝对路径，生成`effective_config.yaml`与两节点日志。`--dry-run`只生成配置与命令、不启动ROS。
Ctrl+C结束两节点。上例使用此前隔离构建的VIO；回环修改不需要重编译VIO，
不过使用不支持新初始化的旧VIO节点时不能启用无结构初始化。

手动启动时，两个节点都应接收同一份配置。`loop_closure_enabled: 1`不影响其他只启动VIO的
历史仅VIO脚本；不能将仅修改开关误当作已经启动回环进程。

## 词袋与GPU边界

默认文件为`../../support_files/brief_k10L6.bin`和`../../support_files/brief_pattern.yml`，
相对**当前传入的配置文件所在目录**；绝对路径也可。空字符串使用ROS包安装位置的资源。
复制配置到别处时必须修正路径；统一入口已处理，闭环对照入口使用冻结资源的绝对路径。

- 继续使用原256-bit DVision BRIEF、原采样模式与DBoW2词袋，**没有改用CUDA ORB**。
- `loop_gpu_brief`：CUDA执行256组像素位比较，CPU保留原9×9/σ=2高斯平滑，避免平滑舍入
  改变词袋描述子。FAST检测、描述子bitset打包/解包仍为CPU。
- `loop_gpu_matching`：CUDA执行全量Hamming最近邻匹配，距离相等时取最早下标，保持原行为。
- 图像传输、GPU内存分配、描述子打包/解包的耗时均计入微基准；它不是只计核函数耗时。
- DBoW2建库/检索、PnP-RANSAC、Ceres位姿图仍为CPU。前端`use_gpu`不会控制这两个开关。
- GPU加速不会降低几何验收门槛、改善VIO尺度，也不能保证产生闭环或提高精度。

## 参数来源、单位、范围与依赖

下表与主配置注释共同构成参数契约。数值默认继承修改前当前上游实现；新增开关/路径/日志/软预算
属于工程控制项，不是论文最优值。归一化PnP门槛默认仍`10/460`，没有因为本机焦距不同擅自改动。

| 参数（`loop_`前缀） | 默认 | 单位、范围、依赖 |
|---|---:|---|
| `closure_enabled` | 六配置0；缺省1 | 0/1；独立进程开关，不能自动启动节点 |
| `vocabulary_file` | 主配置相对路径 | 字符串，BRIEF二进制词袋；空值用安装资源 |
| `brief_pattern_file` | 主配置相对路径 | 字符串，四组256个采样偏移；必须与训练词袋匹配，不能仅凭可读性认证匹配 |
| `vins_topic_prefix` | 六配置空；缺省`/vins_estimator` | 字符串，空或绝对命名空间、不以`/`结束；环境覆盖优先 |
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

## 诊断与“最佳设置”的边界

### 本机实测后推荐的起点（不是全序列最优）

Orin/CUDA12.6/OpenCV4.8，3次热身＋21次计时取中位数。只读提取Outdoor_01、Indoor_13、
Static_flapping_18各第301张左图，**未回放bag或运行VIO**；“窗口点”是150个均匀抽取的FAST点，
不是VIO实际历史轨迹。CPU/GPU在这三张图的全部描述子位及最近邻结果一致。

| 单帧图像 | FAST点 | CPU/GPU提取（ms） | CPU/GPU 150×FAST点匹配（ms） |
|---|---:|---:|---:|
| Outdoor_01 | 731 | 6.49 / 10.11 | 8.92 / 3.07 |
| Indoor_13 | 204 | 3.91 / 8.00 | 2.51 / 2.63 |
| Static_flapping_18 | 1204 | 9.36 / 12.38 | 14.69 / 3.93 |

“提取”包括CPU FAST、完整图像BRIEF和窗口BRIEF两次调用，GPU列计入分配/搬运/打包。
不包括词袋、相机投影、ROS同步、PnP或图优化；不是整个回环节点的加速比。
合成2000/5000点的单次BRIEF可在GPU变快，但真实图像的“小窗口＋整图”组合在本次三帧均更慢。

据此推荐：

```yaml
loop_closure_enabled: 1
loop_gpu_brief: 0       # 本次真实图像提取均CPU更快
loop_gpu_matching: 1    # 数百至上千历史描述子匹配时的候选；低纹理/很少特征可设0
loop_vins_topic_prefix: ""
```

低特征室内场景优先`loop_gpu_matching: 0`。为了不把单帧微基准冒充长期验证，
六份主配置保留回环/GPU默认0，按需手动开启。检索、PnP和图优化参数保留上表默认；
不存在已经认证适用于六个传感器/模式与全部扑翼序列的一套“最佳参数”。

`loop_events.csv`保留原五列并追加词袋分数、检索数量、BRIEF匹配数、PnP内点、相对偏航/平移与
分阶段耗时。拒绝原因包括`minimum_index_gate`、`no_retrieval`、`best_score_gate`、
`secondary_score_gate`、`insufficient_brief_matches`、`insufficient_pnp_inliers`、`yaw_gate`、
`translation_gate`；接受为`accepted`。没有运行的阶段数值0表示未执行，不能当作零耗时/零物理误差。
`loop_frame.csv`记录整帧耗时/队列；`loop_optimizations.csv`和最终图导出沿用原评测形式。
历史冻结结果不会补造这些新列。

当前36组实验有词袋候选但没有几何验收成功的闭环，所以没有依据给出精度“最佳门槛”。
推荐保留上述默认检索与几何门槛、空图启动、不保存匹配图，再根据分阶段诊断分析拒绝原因。
不能通过单纯降低门槛把“有闭环”当成更准确。GPU的推荐必须依据包含搬运/打包的实测，
即使单核微基准更快，也仍需真实回放、VIO同时占用GPU时的吞吐/尾延迟验收。

数值/配置测试：`ctest --test-dir build/loop_fusion --output-on-failure`；
微基准：`build/loop_fusion/test_loop_gpu support_files/brief_pattern.yml`。
本次验证与性能记录另存工作区`results/loop_configuration/`，不重跑之前失败或调整原实验结果。
