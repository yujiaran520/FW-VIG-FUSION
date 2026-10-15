# v0.2：DRT-L/T＋第三方无结构 VI-BA

## 当前实现与四种模式

改进初始化已替换旧独立VI-BA，不存在旧/新BA选择器或失败回退。原SfM及VINS-Fusion
有结构后端保留。只有单目+IMU可启用；双目或无IMU启用会报错。扑翼预积分独立、默认关闭。

```yaml
structureless_initialization: 1   # 0保留原SfM，1启用下列四模式之一
structureless_init_drt_mode: 0    # 0=DRT-L松耦合，1=DRT-T紧耦合
structureless_init_refine: 1      # 0仅DRT，1加第三方VI-BA修正移植
```

| 模式 | drt_mode | refine |
|---|---:|---:|
| DRT-L | 0 | 0 |
| DRT-L＋VI-BA | 0 | 1 |
| DRT-T | 1 | 0 |
| DRT-T＋VI-BA | 1 | 1 |

全部主配置默认`structureless_initialization: 0`，不以历史离线结果冒充在线精度提升。
`refine=0`真正不调用Ceres联合求解，但仍执行几何、残差、条件和后端深度验收。
L/T由配置预先确定，不因拒绝自动换另一种，不回退SfM，不按GT选解。

## 来源、许可证与修正边界

- 第三方：<https://github.com/BurhanMuhyiddin/DRT-VIO-INIT-Structureless-VI-BA>，
  commit `1ef55a9310023e38d1c970d7302d16597ef4e3f0`，GPL-3.0。
  不是已确认的论文作者官方实现。原始参考文件、许可证和哈希保留在
  `vins/third_party/structureless_vi_ba/`。
- DRT-L/T直接编译官方 `boxuLibrary/drt-vio-init` 的固定核心，commit
  `fb0ac8d3fc4d9f683888565882838b6f1c330435`；来源/哈希/GPL/Sophus许可证在
  `third_party/drt_vio_init/`。第三方T与官方一致，L求解一致、仅输出重力坐标变换不同。
  为避免重复类/全局变量与两套预积分交叉，采用官方核心＋统一坐标交接，没有运行时回退。
- 不能直接复制第三方原Plus/Jacobian：实测数值差分失败。生产移植使用真实四元数
  manifold＋自动求导，保留第三方的raw射线极线残差、SO(3) Log IMU残差、固定世界重力、
  全部有效共视帧对和DOGLEG/SPARSE_SCHUR图结构。
- 第三方固定10帧数组改为动态完整窗口（当前VINS为11状态），拒绝塌缩基线，不返回假零残差。
  固定首位置与首姿态的yaw规范，**不固定可观测roll/pitch**；接近欧拉图奇异点明确拒绝。
- 保持VINS现有`IntegrationBase`的完整每轴协方差及密度/离散解释，将其残差/协方差
  顺序一起置换为第三方的`[R,V,P,BG,BA]`；状态接口仍为VINS的`[v,ba,bg]`。
  不沿用第三方独立预积分中bias协方差的无dt累计，也不改传感器噪声。原生信息矩阵还
  丢弃运动/bias交叉项与bias非对角项；本移植保留VINS这些项，不宣称加权代价逐位等价。

因此这是**第三方修正移植版**，不是未经修改的第三方二进制，也不继承旧实验精度数值。
具体文件映射和差异见`third_party/structureless_vi_ba/PORTING.md`。

## 计算与交接

1. 校验观测/时间/外参/削顶；复制传统预积分，原测量及在线状态不变。
2. 中点IMU样本送入所选官方DRT-L或DRT-T。两者共享原gyro 200次/Cauchy/DOGLEG，
   无可配置gyro秒预算；保留原求解流程，不在窗口内重新择种子。
3. 检查完整有限种子，记录原重力模长及投影量，按自身重力对齐+Z；P/R/V共旋转，
   body bias不旋转。gravity采用VINS正号：`p''=R*(acc-ba)-g`。
4. refine=1时优化全部P/R/V/ba/bg，重力固定`[0,0,g_norm]`，无地图点/深度变量。
   使用所有通过基线/去旋转视差保护的共视帧对，无旧top-K、单位射线噪声传播或轨迹归一化。
   权重从硬编码458.654/1.5改为实际`focal_length/pixel_sigma`。
5. 私有预积分按当前bias精确重积分；大bias步长触发后续求解轮，不作为物理拒绝门槛。
   终态另建精确重积分图检查RMS与去规范Jacobian条件，不引入人工速度/bias先验。
6. 物理范围、残差、条件、正深度/重投影及数量比例均通过才原子交接。减首IMU位置，
   P/R/V使用相同重力/yaw变换；bias保持body系；在线预积分按每帧bias重建。
   原有有结构后端、滑窗、特征管理和扑翼状态交接保持一致；失败不提交任何在线状态。

## 参数（所有主配置显式列出28项）

除第一项外均加`structureless_init_`前缀；无修改标定或物理噪声。

| 键 | 默认 | 单位／作用 |
|---|---:|---|
| structureless_initialization | 0 | 0/1总开关；0=原SfM |
| drt_mode | 0 | 整数0=L，1=T；其他值拒绝 |
| refine | 1 | 0/1，联合VI-BA开关 |
| diagnostics | 1 | 新分支逐尝试诊断 |
| reject_clipped_imu | 1 | 按已有非零imu_clipping_limits拒绝平台/超限 |
| min_tracks / min_pair_tracks | 30 / 15 | >=3；轨迹/深度下限、相邻匹配下限 |
| min_span_s / max_span_s | 0.5 / 5 | 秒；沿用真实保留窗口，不自动扩大 |
| min_parallax_px / min_baseline_m | 1.5 / 0.005 | 等效像素／米；退化几何保护 |
| pixel_sigma | 1.5 | 像素；第三方极线权重=focal_length/pixel_sigma |
| iterations | 1000 | 每轮上限[1,1000]，第三方原值 |
| solver_time_s | 0.5 | 秒；跨轮累计Ceres软预算，不含种子/构图/重积分/SVD/交接 |
| relinearizations | 3 | 最大联合求解轮数[1,10]，终态另加无求解验收轮 |
| huber_sigma | 1 | 第三方视觉核尺度，IMU不加鲁棒核 |
| function_tolerance / gradient_tolerance / parameter_tolerance | 1e-20 | 三项第三方收敛容差，>0；不是精度保证 |
| min_condition_ratio | 1e-6 | (0,1)，列归一化去规范数据Jacobian最小/最大奇异值比 |
| max_visual_rms / max_imu_rms | 3 / 5 | 未鲁棒残差RMS；视觉门槛也用于交接重投影 |
| min_depth_fraction | 0.6 | >=4帧轨迹中所有观测正深度且重投影合格比例 |
| max_speed_mps | 30 | m/s，物理拒绝门槛 |
| max_acc_bias / max_gyr_bias | 2.5 / 1 | m/s²／rad/s，物理拒绝门槛 |
| max_acc_bias_step / max_gyr_bias_step | 0.2 / 0.02 | m/s²／rad/s，只触发重积分，不是绝对bias门槛 |

移除并明确拒绝`structureless_init_max_pairs_per_track`（旧BA专属无效参数）及已废弃
`structureless_init_gyro_time_s`、`structureless_init_gyro_iterations`。旧配置需迁移，不能静默忽略。
所有数值仍是工程候选，尤其保留0.5秒预算不等于第三方无时限原入口。所有共视帧对共享像素，
不是完整相关观测白化；条件代理不是后验不确定度或完整可观测性证明。

## 构建、安装、重放与诊断

```bash
bash scripts/build_initialization.bash
source setup_vins.bash
source install/initialization/vins/share/vins/local_setup.bash
ros2 run vins vins_node /absolute/path/config.yaml
```

独立构建/安装为工作区`build/initialization`及`install/initialization/vins`，
不覆盖旧`install/vins`或历史实验。正常工作区安装需显式重新构建vins；仅改YAML不会更新旧二进制。
统一启动脚本显式指定`--vins-binary`，benchmark入口用`VINS_NODE_BINARY`与`VINS_CONFIG_OVERRIDE`。
开发临时构建可用`INITIALIZATION_BUILD_DIR`覆盖；安装保留在工作区，不依赖OpenCode缓存。

离线输入入口（不读GT，不启动bag）：

```bash
# CONFIG INPUT_DIRECTORY OUTPUT_PREFIX REFINE [RAW_SEED|-] [DRT_MODE]
install/initialization/vins/lib/vins/replay_initialization config.yaml input_dir output 0 - 0
install/initialization/vins/lib/vins/replay_initialization config.yaml input_dir output 1 - 1
```

可选导入仅接受算法候选raw CSV，不重新求gyro，不能导入GT；导入来源另记`imported_candidate`，
DRT_MODE仅描述预声明模式，不把导入候选误标为本次求得的L/T。
五模式在线入口为`run_euroc_initialization_modes.py`。旧两路支持入口`run_euroc_initialization.py`
接受`--drt-mode 0|1 --refine 0|1`，只对新建计划有效；旧冻结计划/二进制不改，不执行失败重跑。

内部CSV新增`seed_backend=official_drt_l|official_drt_t`、`refinement_backend=burhan_viba_port|none`、
`drt_mode`、`native_converged`、`solver_termination`，保留seed/refinement/total分项计时。
native_converged仅指最后Ceres轮CONVERGENCE；生产交接允许预算内可用有限解继续完整验收，
不等同于第三方原入口的只收敛才写回。`seed_solved/refinement_solved/candidate_available`
独立于工程接受，失败有限候选仍可留证评分。未测量的gyro-only时间/尺度/种子条件写NaN。

公共`diagnostics=1`继续记录SfM/新模块的initialization_events、首次/接受窗口输入、
后端前后状态。连续有限输出不等于物理正确，既有`failureDetection()`被禁用的问题未在本轮改动。
原SfM文件与后端残差/求解器不因初始化移植而改变。

## 验证与历史边界

测试应覆盖两种种子、四种模式、真实流形差分、raw视觉残差、Log IMU残差与置换白化、
非零bias/非零外参、私有重积分、无精化零次联合求解、非法配置和退化拒绝、失败不提交及
接受后进入原有后端。数值测试通过不代表EuRoC或扑翼在线可靠性认证。
五序列×五方法完整单次在线对照已完成，见[结果摘要](../../docs/euroc_mh_v0.2.md)。
24项有完整执行确认，MH_04 / L＋BA缺原bag退出码；DRT-L三条未初始化。不能宣称全面超越SfM。
发布同步仅复核源码/数值/配置，不重复数据集实验，不复用旧三路结果冒充修正版精度。

原独立VI-BA文档及旧审计脚本已移出当前代码树，归档于工作区
`results/maintenance/20261015_source_cache_cleanup/retired_sources.tar.gz`；对应源码/失败结果也在
历史冻结results中保留，当前构建不编译该实现。上述历史归档仅在原开发工作区，不随GitHub发布。
