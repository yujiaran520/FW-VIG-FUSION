# v0.2工具入口

仓库为平铺ROS包布局；默认运行根目录是仓库根目录，不要求旧工作区目录名。
`VINS_WORKSPACE_ROOT`可指定运行/安装/数据根；源码另放时用`VINS_SOURCE_ROOT`。
所有回放仅在显式运行命令时启动；发布验证不播放数据集。

## 构建与测试

- 主构建：根README中的`colcon build`；需要匹配ABI的CUDA OpenCV、cv_bridge、Ceres。
- `build_initialization.bash`：已构建camera_models后，隔离构建/测试/安装vins至`install/initialization/vins`。
  支持`INITIALIZATION_BUILD_DIR/INITIALIZATION_INSTALL_DIR/INITIALIZATION_BUILD_JOBS`及追加CMake参数。
- `build_loop_options.bash`：独立回环包，支持`LOOP_BUILD_DIR/LOOP_INSTALL_DIR/LOOP_BUILD_JOBS/LOOP_ENABLE_CUDA`。
  CUDA架构用追加`-DCMAKE_CUDA_ARCHITECTURES=87`指定（87仅为Orin示例），不硬编码本机CUDA路径。
- `python3 -m unittest discover -s scripts -p 'test_*.py'`：配置、上游哈希、残差接口、计划、评分及报告合约。
  `euroc_test_fixture.py`是合成夹具，不读取真实数据；`fixtures/fwaf_configuration_baseline.json`保存独立历史配置摘要。
- C++初始化测试由vins的BUILD_TESTING启用；独立扑翼数值测试：
  `cmake -S vins/tests -B build/flapping_tests && cmake --build build/flapping_tests && ctest --test-dir build/flapping_tests`。

## 统一启动：不启动bag/RViz

```bash
source setup_vins.bash
python3 scripts/run_vins_with_loop.py --help
python3 scripts/run_vins_with_loop.py config/euroc/euroc_mono_imu_config.yaml \
  --output results/manual_run \
  --vins-binary install/vins/lib/vins/vins_node \
  --loop-binary install/loop_fusion/lib/loop_fusion/loop_fusion_node
```

若使用隔离初始化安装，将`--vins-binary`改为`install/initialization/vins/lib/vins/vins_node`。
脚本复制配置、解析相对资源路径；`--override`接受平坦功能参数，拒绝旧键/重复键，保留矩阵数值。
回环启用前，需按根README获取`support_files/brief_k10L6.bin`。

## 五方法EuRoC单次完整对照

需自行提供`data/ROS2/euroc/manifest.csv`，列为`sequence,bag,ground_truth`；bag路径相对该目录，
含ROS2 metadata和zstd文件，话题`/cam0/image_raw`与`/imu0`；ground_truth是同目录下相对TUM路径。
仅选择MH_01～MH_05。可用`EUROC_DATA_ROOT`指定只读外部数据目录。
原生17列GT应放`data/euroc_native_truth/<完整序列名>.csv`，只作事后评分，与TUM逐行核验。
`fetch_euroc_native_truth.py`可显式下载固定commit的OpenVINS镜像；不自动下载数据集。

```bash
source setup_vins.bash
export VINS_WORKSPACE_ROOT="$PWD"
export PYTHONDONTWRITEBYTECODE=1
python3 scripts/run_euroc_initialization_modes.py plan --output results/new_five_modes \
  --estimator install/vins/lib/vins/vins_node \
  --loop install/loop_fusion/lib/loop_fusion/loop_fusion_node \
  --native-truth data/euroc_native_truth
python3 results/new_five_modes/provenance/run_euroc_initialization_modes.py run \
  --output results/new_five_modes
```

默认estimator为隔离安装；上例显式选择colcon安装。输出必须新建；计划冻结源码/脚本/二进制/标定/GT/输入哈希。
25项顺序循环平衡执行，先无bag预检；已有state项（含失败或中断）不重放。控制器应托管于稳定终端/服务，
中断后先核对并停止遗留进程，不将缺失退出码填0。不会自动改参、穷举滑窗、SfM回退、重跑或关机。
报告可仅重评：`python3 scripts/run_euroc_initialization_modes.py report --output results/new_five_modes`。
协议与指标边界见[euroc_initialization_modes_protocol.md](euroc_initialization_modes_protocol.md)。

## 历史工具边界

`run_euroc_initialization.py`保留旧两路接口及支持库；它的`relinearized`模式会额外解离线固定窗，
**不属于v0.2的25次完整在线对照**，不要用于把当前实验改成额外择优求解。
`validate_*`仅为显式离线诊断工具，不自动用于五模式主入口。
`benchmark_v0_gpu.bash/run_fwaf_v0_all.bash/evaluate_fwaf_v0.py/report_fwaf_v0.py`为V0.1继承的基线工具，
不自动开启新模块。工作区文档中提到的旧扑翼机制/削顶研究脚本与完整results不在本发布范围。
