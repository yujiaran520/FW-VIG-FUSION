# VPS配置结构与参数设置依据

## 0. 配置分工与边界

- **`fgi_vig_fusion.yaml`：FGI_Masala专用。** 当前默认入口读取它。保留原FGI的有效参数、地图区域、本机凭据、标定引用和巡航窗口；此次只改名、分组并显式列出原代码默认值，不重新调参。
- **`fw_vig_fusion.yaml`：扑翼FWAF-VID待验证模板。** `profile.ready: false`会在读取bag／地图或创建节点前拒绝启动；VINS、VPS和预处理也关闭。标定、地图、窗口、高度均不冒用FGI。不能仅把`ready`改成true就当作已验证。
- 参数值多为**工程先验和冻结测试设定，不是最优参数或安全认证**。传统／深度不是等算力消融；扑翼振动、相机方向、地面模型、IMU滤波与时间同步必须另行核验。
- 修改YAML后需重启节点；当前不支持运行中自动应用所有参数。

## 1. 总—分结构

```yaml
vps:
  # 一、通用选项
  enabled: true
  backend: classical                  # classical：传统；onnx：深度
  # 输入输出、地图、坐标原点等通用信息也放在这一段
  common:
    schedule: {}                       # 调度与线程
    image: {}                          # 查询图处理
    search: {}                         # 朝向/尺度/快路径/审计/精确模板网格
    template: {}                       # 地图裁片范围、旋转历史、失锁处理
    quality: {}                        # 两后端共用质量和连续确认门槛
    prediction: {}                     # 可选VINS辅助，默认关闭
  # 二、传统参数
  classical: {}                        # AKAZE或RootSIFT，描述子及距离匹配设置
  # 三、深度学习参数
  onnx: {}                             # SuperPoint/LightGlue，模型和推理资源
```

`common.search`的键映射为ROS节点`alignment_*`，`common.template`映射为`kernel_*`，其余匹配公共键保持原名；`common.prediction`由相机设置一起转换为`prediction_*`。统一转换实现在`src/FW-VPS/src/fw_vps/parameters.py`和`prediction.py`，启动、查看器与当前实验入口共用。

这里的`common.search`是VPS图像搜索；根级`alignment`是VINS→地图SE(2)坐标对齐，不能混为同一开关。更换`backend`不会关闭公共几何、双曝光确认、缓存或失效回退。

新结构拒绝在`classical`重复放公共字段，也拒绝同时配置旧`vps.prediction`和新`vps.common.prediction`。读取历史冻结协议时仍支持旧的平面`classical`字段；历史实验和哈希清单不追写重命名。

## 2. 一、通用选项

### 2.1 后端、输入输出与地图

以下“当前值”均指FGI配置，不代表扑翼验证值。

|参数|当前值／含义|设置原因与约束|
|---|---|---|
|`enabled`|true|FGI完整系统启用VPS；扑翼模板false，防止误启动。|
|`backend`|classical|保留原默认部署路径，不因某轮结果局部较好就自动换后端；设onnx选深度。|
|`camera_topic`|空字符串|从引用的VINS标定配置读取去畸变左图话题，避免两模块使用不同图像。|
|`camera_compressed`|false|当前共享图为`sensor_msgs/Image`；不是对数据存储是否Zstd压缩的设置。|
|`reference_image`|现有FGI投影GeoTIFF路径|必须有独立合法的米制投影参考；已有路径不保证缓存仍有效。准备新地图须明确授权。|
|`map.source`|保留既有选择|offline仅使用现有有效本地图；mapbox仅控制显式地图准备，不代表启动时自动下载。|
|`map.mapbox`|保留既有FGI区域、分辨率、请求与缓存限制|这些是地图获取参数，不是匹配算法；不得将FGI区域复制为扑翼飞行区域。具体获取字段见下表。|
|`frame_id`|map|VPS、已对齐VINS和UKF必须采用同一坐标轴约定。|
|`origin_override`|false|默认使用投影图原点；不是以原点作为定位真值或位置测量。|
|`origin_easting/northing`|0/0，当前不启用覆盖|只有origin_override=true才使用；单位为投影米，不能填经纬度。|
|`output_topic`|/odometry/vps|经几何补偿的机体位置给UKF。|
|`ground_topic`|/odometry/vps_ground|保留图像中心地面落点，与机体位置分离，避免不补偿就直接融合。|

地图获取配置中的区域／缩放等值保留，不复制任何私有令牌或整段本机配置：

|`map.mapbox`参数|FGI值／含义|设置原因|
|---|---|---|
|`download_approved`|false|下载须另行授权；不是跳过有效期或运行时自动刷新的开关。|
|`access_token`|本机私有值，不展示|保留在重命名后的FGI配置，不复制到扑翼模板或说明。|
|`token_env`|MAPBOX_ACCESS_TOKEN|允许从环境注入凭据，便于发布时不带私人令牌。|
|`bounds_wgs84`|原FGI授权区域|固定搜索参考范围，避免按结果移动地图来救活匹配；扑翼必须另填对应区域。|
|`zoom`|18|既有地图瓦片细节级别，维持跨轮对照；不是网络输入尺寸。|
|`target_epsg`|32635|FGI所在地区UTM米制坐标，不将Web Mercator像素直接当真实米；不能照搬到其他地区。|
|`resolution_m`|0.3|投影参考图每像素约0.3m，定义模板像素对应的物理范围；重采样不保证原影像拥有同等真实分辨率。|
|`max_tiles`|128|瓦片请求数量有界，防止误配置导致广域下载。|
|`max_source_pixels`|16777216|源图像拼接像素上限，约束内存和下载规模。|
|`max_output_pixels`|16777216|投影输出像素上限，防止重投影生成超大图。|
|`cache_days`|0.5|保留12小时缓存期限；不是永久授权，不改写旧收据绕过到期。|
|`timeout_s`|20|单次请求超时边界；不是匹配计算预算。|
|`retries`|2|有限重试，避免网络故障无限循环。|

所有地图获取字段以当前`fw_map`校验器为准；本次没有更改地图获取数值、收据或有效期，也没有刷新地图。

### 2.2 `common.schedule`：调度

|参数|FGI值|设置原因|
|---|---:|---|
|`match_interval_ms`|1000|目标约1Hz尝试，给VINS并发留空间；不是每帧图像都匹配，也不保证每秒成功定位。|
|`opencv_threads`|6|保留此前Jetson测试条件，限制OpenCV线程竞争；0表示库默认，扑翼模板用0，未声称6对其他场景最优。|

### 2.3 `common.image`：查询图处理

|参数|FGI值|设置原因|
|---|---:|---|
|`roi_size`|0|不裁中央ROI，保留地物和几何覆盖；非0会改变匹配内容，应另做覆盖率对照。|
|`query_scale`|1.0|当前统一实现明确要求1.0；不能通过填0.5悄悄降低图像细节或改变对照口径。ONNX内部长边限制另算。|
|`clahe_clip_limit`|0|关闭CLAHE，避免未验证的增强改变传统／深度特征分布；正值才启用局部对比度增强。|

处理的是节点内部工作副本，不改写数据集像素、原始消息、记录时间或采集时间。

### 2.4 `common.search`：搜索、快路径和审计

|参数|FGI值|设置原因|
|---|---:|---|
|`budget_ms`|900|1Hz周期内留约100ms工程余量；仅决定是否再启动候选，已启动的同步GPU推理不可抢占，所以不是硬900ms上限。|
|`max_attempts`|3|限制每曝光串行重匹配次数，避免朝向尺度穷举；不是每帧执行8×3=24次。|
|`ambiguity_radius_px`|30|同帧已搜索的通过候选相距过大则拒绝；单位原地图像素，不代表已证明全图唯一。|
|`initial_cost_ms`|250|首轮没有历史耗时时的候选准入估计，之后按实测更新；不是人工添加250ms等待。|
|`audit_interval_s`|5|稳定快路径仍需周期多候选歧义检查，避免永久锁死单一候选；受软预算约束，不是硬实时审计承诺。|
|`fast_min_confirmed`|3|普通快路径要求连续至少3次已确认输出，避免尚未稳定就停止搜索。|
|`fast_inliers`|30|高于普通20内点门槛，为跳过额外候选增加证据要求。|
|`fast_inlier_ratio`|0.5|高于普通30%内点率；不得拿更快作为降低几何质量要求的理由。|
|`fast_coverage`|0.15|比普通8%覆盖严格，避免内点都集中在小块地物。|
|`fast_reprojection_px`|2|快路径残差需比普通3px更小；单位对应检查中的图像／模板坐标。|
|`fast_displacement_fraction`|0.15|候选相对上一VPS锚点变化不超过活动核宽15%，限制突然跳点。|
|`fast_rotation_deg`|5|普通快路径只处理相邻姿态变化较小的稳定情况；并非搜索只支持±5度。|
|`fast_max_age_s`|2.5|旧锚点超过此时长不走普通快路径，防止“曾经稳定”被长期沿用。|
|`tile_step_fraction`|0.125|模板中心量化到核宽1/8的重叠网格，增加精确特征复用；会改变裁片边界，因此不是无条件无损优化。|
|`tile_angle_deg`|5|参考模板朝向量化到5度格点，减少连续小转角导致的缓存失效；真实重采样／提特征，不直接旋转描述子。|

普通快路径不能绕过原质量门槛。VINS辅助快路径另要求健康运动先验、先验一致、连续确认和非审计状态；仍保留双曝光确认。上一轮优化及VINS辅助的收益均有限，故不把这些值称为已求得的最优解。

### 2.5 `common.template`：地图裁片与失锁处理

|参数|FGI值|设置原因|
|---|---:|---|
|`size_px`|300|初始局部地图核宽，沿用冻结对照；其米制范围取决于地图分辨率。|
|`max_size_px`|900|失败／足迹填满时允许扩大搜索，但给范围设上限。|
|`output_width`|0|模板输出与查询图同宽，保持几何一致；缩小原地图范围不等于缩小网络输入像素。|
|`rotation_history`|10|对已确认朝向作短期平滑，减少单帧噪声；不是对未确认结果建立永久锚点。|
|`max_rotation_change_deg`|30|拒绝相邻估计的大角度跳变，也用于连续曝光朝向一致性。|
|`rotation_std_deg`|15|最近旋转估计过于不稳定时拒绝，避免只凭内点数量接受不稳姿态。|
|`grow_fill_ratio`|0.85|足迹占模板过满时扩大，防止真实运动很快越界。|
|`grow_factor`|1.25|每次渐进扩大25%，避免一下跳全图导致算力和歧义暴涨。|
|`failure_growth_interval`|2|已有锚点时每两次失败尝试扩大；这是原代码默认值，本次只是显式写入。|
|`reset_failures`|5|连续失败达5次清除旧追踪状态，重新获取。|
|`timeout_s`|5|锚点过期不继续当作可靠搜索中心。|

### 2.6 `common.quality`：公共质量和发布

|参数|FGI值|设置原因|
|---|---:|---|
|`min_inliers`|20|必须是独立一对一对应内点，防止重复计点抬高证据。|
|`min_inlier_ratio`|0.3|匹配集合中至少30%支持几何模型；与LightGlue置信阈值不是同一指标。|
|`ransac_threshold_px`|3|USAC_MAGSAC几何残差阈值，保留冻结值；不是地理误差3m。|
|`min_inlier_coverage`|0.08|内点凸包至少覆盖查询图8%，拒绝集中在一小簇的退化解。|
|`max_jacobian_condition`|2.5|限制局部投影的各向异性退化，过滤不可信单应矩阵。|
|`scale_tolerance_factor`|1.8|估计尺度须在声明高度／标定先验附近的容许范围内；不是给轨迹做Sim(3)尺度拟合。|
|`max_center_extrapolation_ratio`|0.15|图像中心离内点支撑区域不能过远，限制外推定位。|
|`confirmation_frames`|2|不同采集时间的连续曝光确认后才发布，防止单帧偶然解。|
|`max_confirmation_gap_s`|3|确认间隔过大重新计数，不把很久以前的候选当连续证据。|
|`max_ground_speed_m_s`|15|连续确认的位置跳变上限之一，不是声明FGI实际飞行15m/s。|
|`position_jump_slack_m`|10|为图像落点偏移／姿态等保留松弛，联合速度×时间限制跳变；过宽会容忍错点，过窄会漏真解。|
|`position_covariance_xy`|4|发布方以此为工程基础方差，按`4/max(0.1,内点率)`调整；后续几何补偿另增加高度／姿态不确定性。不是实测定位RMSE=2m的证明。|

### 2.7 `common.prediction`：可选VINS引导

|参数|FGI值|设置原因|
|---|---:|---|
|`enabled`|false|已实现但开关对照仅小幅加速，精准率／覆盖率略回退，保留默认关闭。|
|`topic`|/odometry/vio|只用已完成地图对齐的VINS；不能填原始/odometry或UKF融合输出形成误导／反馈。|
|`frame_id`|map|必须与VPS地图轴一致，不能把局部world位置当成地图位置。|
|`max_age_s`|0.35|容许此前约0.2s的VINS输出年龄及有限速度外推，超过则退回；不是无限预测。|
|`max_anchor_age_s`|3|需要近期VPS锚点，相对运动无法解决没有地图锚点的冷启动。|
|`max_sync_gap_s`|0.2|禁止跨大空洞插值姿态。|
|`history_s`|10|覆盖近期锚点与输入延迟，且内存有界。|
|`min_samples`|6|收集基本连续历史后才允许先验，避免单条消息立即引导。|
|`min_radius_m`|5|即便运动看似准确也保留最小搜索余量，吸收建模和姿态偏差。|
|`max_radius_m`|25|不确定性超过此值时放弃辅助，不把大半径伪装成精准预测。|
|`max_speed_m_s`|15|VINS健康检查限值，不同于普通确认门控的同名字段，二者分别作用于输入与输出。|
|`max_acceleration_m_s2`|10|识别输入突变／发散，不证明扑翼高频振动可直接采用此值。|
|`max_yaw_rate_deg_s`|90|拒绝不可信的快速姿态跳变。|
|`max_position_variance_m2`|100|输入位置协方差过大则不用，防止高不确定性仍收缩搜索。|
|`drift_m_s`|0.5|搜索余量随锚点年龄增长，承认VINS漂移。|
|`sigma_multiplier`|3|放大速度方差对应的余量；整体半径仍是工程规则，不是经过验证的3σ概率保证。|
|`cooldown_s`|2|异常后短暂禁用先验，避免马上重新信任跳变输出。|

## 3. 二、传统参数：`vps.classical`

|参数|FGI值|设置原因|
|---|---:|---|
|`detector`|akaze|当前被多序列测试的传统路径；可选rootsift，但最近对照没有重新验收RootSIFT。|
|`hamming_backend`|cuda|加速AKAZE二进制描述子的Hamming匹配；AKAZE提取本身不是因此变成GPU。选rootsift必须同时设cpu。CUDA依赖不可用时明确报错。|
|`akaze_threshold`|0.0003|沿用FGI较丰富特征的设定，降低阈值增加检测点也增加成本；扑翼模板使用代码起始值0.001，未经验证不直接照搬。|
|`sift_contrast_threshold`|0.02|RootSIFT路径的对比度起始阈值；选择AKAZE时不生效。|
|`max_features`|16000|保留FGI部署特征预算，与深度1024点并非等点数消融；扑翼模板起始12000，不宣称最优。|
|`ratio_threshold`|0.75|传统最近／次近描述子距离比筛选；不是LightGlue的置信分数，不控制深度匹配。|

RootSIFT使用SIFT特征再作RootSIFT归一化，CPU侧FLANN匹配；当前没有“RootSIFT＋CUDA Hamming”组合。

## 4. 三、深度学习参数：`vps.onnx`

|参数|FGI值|设置原因|
|---|---:|---|
|`onnx_superpoint_path`|工作区SuperPoint模型|固定模型保证前后对照，不读取其他工程的模型目录。|
|`onnx_lightglue_path`|工作区LightGlue模型|同上，特征提取和匹配模型需契约兼容。|
|`onnx_max_edge`|1024|限制实际推理输入长边；当前612×512查询图不会被放大到1024。|
|`onnx_max_keypoints`|512（用户当前配置）|限制送入匹配的点数与注意力成本；第一步对照基线为1024，当前用户选择保留512 score。点数截断不等于同比降低SuperPoint卷积计算。|
|`onnx_keypoint_selection`|score|保留原高分截断；可选grid在固定候选池内按网格轮流取高分点。第一步验证768/512，不自动修改部署默认。|
|`onnx_selection_pool_size`|1024|grid先获取同一高分候选池再选点，避免先截成512后才声称全图均匀；不保证候选池之外的弱角点被保留。仅grid使用。|
|`onnx_grid_rows`|6|将查询／参考模板按图像高度分6行，同格内按分数排序；是空间分布规则，不是网络批大小。|
|`onnx_grid_cols`|8|横向8列，合计48格；空格不伪造点，稀疏格耗尽后其余格补足。选择规则不看真值或匹配结果。|
|`onnx_match_threshold`|0.5|LightGlue对应置信阈值，保留冻结默认，不为获得更多确认而事后降低。|
|`onnx_gpu_mem_limit_mb`|512|每个ORT会话的CUDA arena限制，不是整个进程或整个系统的显存硬上限。|
|`onnx_min_keypoints`|256|匹配张量的最小填充长度；填充不是额外真实特征，不能计为内点。|
|`onnx_tracking_enabled`|false|第二步实验开关：只在已有稳定确认且未到审计时，用SuperPoint描述子的双向最近邻尝试直接图像—地图匹配；失败在同一曝光／同一真实模板上调用LightGlue恢复，不把时间跟踪坐标当作地图证据。默认关闭，不随测试自动启用。|
|`onnx_tracking_refresh_s`|3.0|距上次LightGlue通过外部连续确认达到3秒时强制使用LightGlue；轻量确认不能延长此期限。周期多候选审计仍保留。|
|`onnx_tracking_ratio`|0.8|归一化SuperPoint描述子的L2最近／次近距离比，仅供轻量路径；与传统ratio和LightGlue分数阈值分开，重复／零向量不构成独立证据。工程预声明值，不宣称最优。|
|`onnx_tracking_min_similarity`|0.7|轻量双向近邻余弦相似度下限，不是LightGlue置信概率。轻量结果必须通过同一MAGSAC、局部／原地图几何、旋转门控，再通过已有更严格的强跟踪门槛和外部双曝光确认。|

第二步不做FP16、光流坐标累积或VINS预测。冷启动、失锁、审计到期、LightGlue刷新到期都使用LightGlue；轻量对应不足／几何失败／未满足强跟踪门槛时，同曝光完整重试当前模板。外部连续确认如果最终拒绝，清除轻量资格，下一曝光强制LightGlue，不把被拒绝模型提交为锚点。轻量试探与恢复的耗时都计入总耗时；恢复的同步推理不能抢占，因此仍是软预算。保留已配置的点数，不因添加开关自动更改用户选择的512／768／1024。

### 4.1 第三步：FP16混合精度验证

精度由**模型文件本身**决定，不是`onnx_max_keypoints`或`onnx_min_keypoints`决定。
本轮派生模型内部卷积／矩阵乘法／注意力使用FP16，保留FP32外部I/O、归一化和打分等敏感操作；
原C++桥接库不变，不新增一个只改变标签却没有转换模型的`fp16: true`开关。

- 当前FGI中的两个原FP32路径保持不变，不随实验自动采用派生模型。
- 若后续明确采用，仅在`vps.onnx`修改对应的`onnx_superpoint_path`或`onnx_lightglue_path`，其余质量门槛、点数和轻量开关不动，重启节点生效。
- 第三步用512点score，分别比较原FP32、仅LG半精度、仅SP半精度、两者半精度；轻量和VINS均关闭。
- 新文件位于`ThirdParty/supervins_onnx/models/fp16_20261105_v3/`，其中`superpoint_mixed_fp16.onnx`与`lightglue_mixed_fp16.onnx`有转换清单及SHA-256。这表示混合精度，不是纯FP16或TensorRT。
- `fp16_20261105_v1`是类型兼容性失败的保留证据，`v2`是转换器递归插入Cast超时的保留目录，**不可用作部署路径**。最终v3通过独立CUDA profile和真实GPU冒烟，不等于已经证明完整定位无损或推荐部署；完整对照见本轮报告。

深度后端为ONNX Runtime CUDA，不是TensorRT；不可用时不会静默退回CPU。当前没有LoFTR／其他模型的一键后端。传统配置中的detector、Hamming和ratio不改变深度对应算子，公共门控则始终生效。

## 5. 不属于可调YAML开关的内容

- 唯一图像搜索策略仍是`orientation_scale_cache`；旧搜索／旧恢复开关已退役。
- 冷启动8个朝向（45度步进）与1.0/0.8/1.25尺度目前写在实现中，不是YAML列表字段。
- 精确特征缓存强制使用，参考LRU默认64项／96MiB、查询2项／4MiB为代码边界，不是本次新开放的配置项。
- 这些 LRU 字节上限只统计缓存的特征点／描述子，不含整图、ONNX 会话和推理工作空间。
- 当前没有独立的模糊筛选开关。图像质量分层是离线诊断；亮度、Laplacian 方差和 IMU 角速率不直接决定是否发布位置。
- 根级`preprocessing`控制共享去畸变及CUDA，而不是VPS的CLAHE／ROI；根级`geometry`控制图像落点到机体位置补偿；根级`alignment`控制VINS→地图SE(2)初始化；`ukf`控制滤波。各自不是传统／深度专属参数。
- FGI的60m是60_2默认序列标称高度先验，不是在线测得AGL；40/80m实验仍需相应序列配置。扑翼前视／45度相机不能未经核验就套用FGI近下视地平面模型。

## 6. 迁移与复现

当前查看器、ROS launch、地图准备和FGI实验默认均读取`fgi_vig_fusion.yaml`；系统／包名称FW-VIG-FUSION不变。

历史结果目录中冻结脚本和哈希仍记录当时的旧文件名，不回写；旧名现在指向扑翼待验证模板，所以复现FGI请用更新后的当前入口，而不是直接运行历史冻结脚本读取新模板。

此次迁移只做配置整理和默认值显式化。应以转换后的节点参数等价检查和回归测试确认没有改变FGI数值，而不是通过重新跑数据挑选更有利结果。不会自动刷新地图、下载数据或关机。
