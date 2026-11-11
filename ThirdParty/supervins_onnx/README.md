# 独立复制的 SuperVINS ONNX 资源

原开发工作区的依赖从独立SuperVINS部署只读复制，原部署未改动。
本源码发布只提供参考代码、来源清单和许可，**不携带models／runtime二进制目录**。
请单独准备有权使用、与下述接口兼容的权重及C++ ORT CUDA库；不需要source SuperVINS。

- `models/`：SuperPoint、SuperPoint版LightGlue（不是DISK，不是CPU变体）。
- `runtime/`：C++ ONNX Runtime 1.20.1 CUDA，头文件和共享库的独立副本。
- `upstream/`：原提取/匹配及预处理代码的参考副本、SuperVINS GPLv3、ORT许可证与第三方声明。
  参考代码不直接编译；当前FW-VPS桥接实现在 `src/FW-VPS/native/onnx_matcher.cpp`，使用RAII和有界输出。
- `manifest.json`：历史开发依赖99个文件的来源、大小、SHA-256；不是本源码发布文件清单。
- `vins_protection.json`：历史开始时原VINS源码／标定保护快照，不是重构后发布目录的哈希承诺。

## 接口

`superpoint.onnx`：

- 输入 `image`：float32 `[1,1,H,W]`，灰度归一化 `[0,1]`。
- 输出 `keypoints`：int64 `[1,N,2]`，`scores`：float32 `[1,N]`，
  `descriptors`：float32 `[1,N,256]`。

`superpoint_lightglue_fused.onnx`：

- 输入 `kpts0/kpts1`：float32 `[1,N,2]`；`desc0/desc1`：float32 `[1,N,256]`。
- 坐标使用 `(xy-[width,height]/2)/(max(width,height)/2)`，不是直接输入两张图。
- 输出 `matches0`：int64 `[M,2]`、`mscores0`：float32 `[M]`。
- 文件名的 `fused` 不代表SuperPoint与LightGlue的图像对端到端模型。

CUDA、cuDNN继续使用本机系统部署，不复制整套CUDA工具链，也不修改系统库。
构建桥接库使用当前工作区副本的RPATH，不修改全局 `LD_LIBRARY_PATH`。
动态库是本机aarch64部署，不保证可移植到其他架构/JetPack。

仅保留现有上游许可证/声明，不据此对全部模型权重作额外授权保证；对外分发前应核查各权重及依赖的许可。
部署方式与验证见 [ONNX_BACKEND.md](../../src/FW-VPS/ONNX_BACKEND.md)。
