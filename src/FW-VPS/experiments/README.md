# 历史VPS研究报告工具

当前VPS只运行`orientation_scale_cache`，实现为`../src/fw_vps/alignment.py`；
传统／深度仅替换特征对应算子。回归见`../test/test_alignment.py`和`test_alignment_node.py`。

本目录保留基于既有JSON结果的中文报告／图表生成器，不再提供旧搜索、禁用缓存或旧确认策略的运行入口。
已完成研究保留在`results/FGI_Masala/60_2/`的`deep_vps_ablation`、
`deep_vps_cold_start`和`vps_backend_comparison`目录，原始结果及负结果未改写。

退役运行器与改动前相关源码的只读证据位于
`results/maintenance/vps_alignment_unification_20261022/legacy_source/`；其SHA-256见同目录`protection.json`。
归档不是当前API的兼容入口，也不能借旧地图／图像缓存绕过有效期检查。

确认数量仍不代表地理精度；单飞行序列的历史对照不证明跨航次泛化。
地图中心只是搜索假设，有限假设间无歧义不证明全图唯一，900ms是软预算而非实时保证。

## 当前策略多序列无界面测试

`run_multisequence.py`运行五序列×两后端完整无界面回放，以及每序列同60曝光配对及传统1024点控制。
`report_multisequence.py`生成中文Markdown、PNG／PDF静态图表和CSV，并从原始证据重新核验指标。
不重放GNSS、不启动VINS／UKF，不使用旧搜索或无缓存控制。离线真值只用于冻结巡航窗口和条件画像，不能冒称AGL或地理精度。

必须显式授权地图刷新；输出目录必须不存在。可选`--shutdown-on-success`仅在全部运行、报告和保存校验成功后请求关机，失败保持开机。
本机用户配置含私人凭据，不复制配置原文或打印凭据；本轮授权记录与运行协议随新结果保存。

## V0.3 五序列深度融合验证

`run_fusion_multisequence.py --directory <新结果目录> --allow-map-refresh`串行重新回放全部已下载FGI序列，
以原CUDA单目+IMU VINS、ONNX朝向／尺度／缓存VPS和默认UKF验证完整融合链路。
关闭RViz/GUI、不回放GNSS；只适配序列bag、此前冻结巡航窗口和40/60/80m标称高度先验，不调匹配或UKF门槛。

`report_fusion_multisequence.py`只在运行退出后做离线评分：同次VINS与融合共同参考时刻的水平绝对误差、
1s/10s相对位移误差、覆盖率、UKF接受／拒绝与输出年龄；生成按高度和速度分组的中文报告、PNG/PDF和CSV。
未锁定或未融合保留为负结果，N/A不替换为零；每序列一次，不作为高度／速度因果消融或硬实时认证。

纯指标函数见`fusion_metrics.py`，回归见`../test/test_fusion_metrics.py`。
本入口没有关机选项，不会删除历史结果或下载新数据集；地图刷新必须显式获授权并使用新路径。

### V0.3：实时融合1024／768／512点深入对照

`run_fusion_keypoint_budget.py`在已授权的新结果目录中执行五条FGI×三点数×两次反序完整1x回放，
共30个会话。原FP32模型、score选点、朝向／尺度／缓存、VINS原CUDA单目＋IMU和UKF默认保持；
轻量匹配、FP16和VINS辅助VPS关闭。VINS／UKF原代码、标定和主配置不改，只隔离各次输出目录。
地图显式刷新到新路径，整个对照共用一个有效、哈希固定的地图；不改写有效期。

`smoke_fusion_keypoint_budget.py`只用于预检：复制原始序列40s前缀的CDR原字节与记录时间到临时bag，
启动真实VINS、GPU VPS、默认UKF、时钟及记录器；不读取真值，不作为完整原序列或正式结果计数。

`report_fusion_keypoint_budget.py`与`fusion_keypoint_metrics.py`在所有运行节点退出后离线分析：
同次VINS／融合误差、跨预算共同参考时刻及共同RPE终点、补偿后VPS机体位置一致性、
实际UKF接受／创新／迟到拒绝、锁定等待、输出年龄、CPU／GPU及RSS。生成30次指标CSV、
共同时间窗CSV、全状态计数及12套中文PNG/PDF。未运行完成、未对齐或未持续融合全部保留为负例，
N/A不补零，不将成功子集误差视为全序列收益。共同输入bag不代表不同预算取到完全相同的VPS曝光，
也不保证并发VINS轨迹逐位相同；点数效果需结合VINS变化、覆盖与重复性解释。

## 分阶段搜索与精确固定模板对照

当前`orientation_scale_cache`在冷启动／稳定跟踪／恢复间调度：稳定连续确认且首候选满足额外
内点、覆盖、重投影及运动一致性门槛时走单候选快路径，保留每5s多候选歧义审计。
跟踪使用重叠固定空间／朝向网格的真实地图模板和原多尺度层级；精确像素与模型键仍是特征复用条件，
不会直接旋转描述子，也不会以快路径绕过原质量门控或双曝光确认。

`run_strategy_revision.py`仅用于已建立授权／源码快照的新研究目录：
五序列相同60个原始CUDA曝光×传统／深度×冻结改进前／后×两次反序重复；不回放GNSS或启动VINS／UKF。
运行前需冻结`provenance/before/fw_vps`与输入保护清单，刷新地图必须单独获授权；无关机入口。
`report_strategy_revision.py`报告计算阶段、候选数、缓存、确认输出率，以及基于独立锚定官方姿态和
标称地平面的5／10／20m位置一致精准率与覆盖率。后者不是逐像素对应真值或测绘认证精度；
无输出精准率为N/A，不用内点率代替精准率。此配对测试不代表整航程端到端实时性。

参考`ngps_flight/ap_vo2`是上一VPS位置滑窗，不是VINS预测。

## 可选VINS预测辅助（默认关闭）

FGI配置`fgi_vig_fusion.yaml`中的`vps.common.prediction.enabled: true`启用，输入默认`/odometry/vio`，要求是已对齐到`map`的VINS。
节点只在启用时订阅VINS与对齐重置信号；关闭、无输入、未对齐、过期、异常或不确定性过大均使用原搜索。
预测只使用相对位移／转角推进最近VPS锚点，并补偿相机地面落点；不输出预测定位、不向VINS／UKF写回，
不以GNSS／真值辅助搜索。预测候选保留原质量与双曝光门槛、普通区域回退、软预算和周期歧义审计。

`run_vins_prediction.py`使用相同五序列CUDA曝光和真实已记录VINS的因果回放，执行两次反序OFF／ON对照。
只有接收时间和采集时间均不晚于当前曝光的VINS消息才投递，禁止最近邻未来轨迹查询。
`report_vins_prediction.py`验证投递数量，输出中文报告、PNG/PDF和CSV，并分开报告有效先验、实际辅助、
辅助快路径、匹配耗时与输入处理成本。未对齐／无输入序列保留为负例；不是新跑VINS或全航程并发实时认证。

## LightGlue第一步：点数与空间选点

`run_keypoint_budget.py`对五条FGI的相同曝光执行score1024、score768、grid768、score512、grid512
五组FP32对照，每组两次反序处理。完整搜索保留原预算、缓存、质量门槛和双曝光确认，VINS辅助关闭。
另冻结每序列10个预声明曝光的基线首候选，进行固定图像／模板假设的单次LightGlue微基准，
不按成功或真值挑选微基准样本，以区分减点的单次收益和预算回填造成的完整搜索变化。

grid在固定1024高分候选池内按6×8格轮流取高分点，空格不造点，稀疏格耗尽后补足；
保留原索引顺序与描述子对应。不是在已截断到512点之后才分格，也不代表候选池外的角点被保留。
运行需冻结输入、源码和明确地图刷新授权；不下载新数据集、不自动关机。
`report_keypoint_budget.py`输出中文报告、数值CSV与PNG/PDF，保留精准率／覆盖率退化和N/A。
本轮不涉及轻量匹配、FP16或模型权重更换；部署默认仍为1024点score，不能由微基准单独宣布定位提升。

## 第二步：轻量跟踪匹配＋LightGlue恢复

`run_lightweight_tracking.py`分别在1024与512点score下做纯LightGlue／轻量＋恢复开关对照，
五序列相同曝光、两次反序处理，共40个状态会话。用户当前512点及传统后端配置保持不变，
新开关`vps.onnx.onnx_tracking_enabled`默认false；不借本轮自动变更部署方案。

轻量路径是当前SuperPoint描述子对真实地图模板的双向最近邻，不是光流坐标累积。
只有原强跟踪资格且距上次已确认LightGlue不足3秒才尝试；原MAGSAC、双坐标几何、
旋转、强跟踪门槛和外部连续确认均保留。弱结果同曝光回LightGlue，外部确认拒绝则下一曝光
强制LightGlue；轻量结果不能续期原有LightGlue刷新期限，多候选周期审计不取消。

另有400次预声明固定候选评估，强制MNN／LG隔离匹配成本。这是反事实微基准，不能将其
几何通过数当作定位精准率，也不能把未触发轻量的完整路径归为轻量匹配成功。
`report_lightweight_tracking.py`输出中文报告、全状态／失败CSV、5／10／20m位置一致性与覆盖、
实际触发／同曝光恢复计数和五套PNG/PDF。只复用有效本地图；地图到期即停止，不自行下载。
冻结源码、模型、曝光、时间和原质量门槛；不涉及FP16、VINS／UKF运行或新数据集下载。

## 第三步：FP16混合精度

`prepare_fp16_models.py`在隔离工具环境中派生新模型，保留原模型、FLOAT32外部ABI、原Cast节点、
归一化与最终打分等敏感操作；不改生产C++桥接库。`onnx_cuda_probe.cpp`独立验证实际CUDA
Conv／MatMul／MultiHeadAttention的半精度输入，profiling与完整计时分离。预检失败版本保留，
不可拿未通过CUDA类型校验的派生模型跑质量对照。

`run_fp16.py`在相同512点score下比较原FP32、仅LG半精度、仅SP半精度和两者半精度，
五序列×四方案×两次反序＝40会话。轻量和VINS辅助关闭，共用有效地图，不自行下载。
另有400次固定像素假设评估，以及200次完全相同FP32描述子输入的LG精度评估，
分别区分SP点集变化、完整搜索调度变化和纯LG计算差异。缺调用不记0ms；对应一致性不是真值精准率。

`report_fp16.py`输出中文报告、5／10／20m位置一致性／覆盖、失败CSV、固定描述子对应集合
与分数变化、五套PNG/PDF。源码、模型、桥接库、原始曝光／时间、标定与历史结果校验保护。
FGI配置和原FP32路径不随实验自动更改，`512 score`用户选择与关闭的轻量开关保持。
