# Third-party dependencies

v0.3源码只发布依赖说明、参考代码、来源与许可证；`install/`、`build/`、依赖`src/`、
ONNX权重和ORT运行库均由使用者单独准备，不随仓库上传，也不自动下载。
下列版本来自原Jetson开发部署，不代表任意平台均已验证。

可使用仓库内`ThirdParty/install`布局，或通过`FW_DEPENDENCY_PREFIX`指定同布局的外部依赖安装前缀。
该变量不替代ONNX资源路径：权重与ORT CUDA仍分别按`supervins_onnx/models`、`supervins_onnx/runtime`准备。

- `supervins_onnx/`：从独立SuperVINS部署只读复制的SuperPoint/LightGlue模型、
  C++ ONNX Runtime CUDA及来源/哈希记录。仅供新增可选VPS匹配后端，
  不替换以下原VINS依赖；详见该目录README。

The workspace uses these local dependency prefixes:

- `install/opencv-4.8.0-cuda`: OpenCV 4.8.0, CUDA 12.6, SM 8.7, CUDA optical
  flow, image processing, filtering, warping and arithmetic modules.
- `install/ceres-2.1.0-cuda`: Ceres 2.1.0 with CUDA dense linear algebra,
  SuiteSparse, EigenSparse and LAPACK.
- `install/cv_bridge-humble-opencv4.8-cuda`: ROS 2 Humble `cv_bridge` rebuilt
  against the local CUDA OpenCV installation.

In the original development workspace, dependency source trees are under
`ThirdParty/src/` and dependency build trees under `ThirdParty/build/`; neither
directory is distributed in this source release. The CUDA OpenCV deployment
includes CUDA 12.6 compatibility changes and must not be mixed with a system or
pip OpenCV ABI.

Source `../setup_fw_vig_fusion.bash` before running binaries. `../build_fw_vig_fusion.bash` pins
all three prefixes so system OpenCV libraries are not mixed into the process.
The workspace build defaults to one compiler job to avoid exhausting Jetson
memory; set `FW_BUILD_JOBS` only when more memory is available.
