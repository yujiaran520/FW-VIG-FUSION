# FW-VIG-FUSION v0.3

**视觉惯性／视觉地图定位融合系统 · ROS 2 Humble · CUDA**

当前完整源码位于 **[`V0.3`](https://github.com/yujiaran520/FW-VIG-FUSION/tree/V0.3)**。
总仓库由`FW-VINS-FUSION`更名为`FW-VIG-FUSION`，保留原有提交历史和版本分支。
原VINS模块已重构为**FW-VINS**，与**FW-VPS**、**FW-UKF**共同组成完整定位系统。

> `main`用于主页导航，不是V0.3源码镜像。请切换V0.3后再按新结构构建，不要混用main的旧包名和新入口。

## 模块与结构

|模块|V0.3源码目录|职责|
|---|---|---|
|FW-VINS|`src/FW-VINS`|CUDA视觉前端、单／双目IMU、有结构滑窗后端|
|FW-VPS|`src/FW-VPS`|传统AKAZE或SuperPoint＋LightGlue ONNX地图匹配|
|FW-UKF|`src/FW-UKF`|水平位置、速度状态融合|
|系统集成|`src/fw_vig_fusion`|共享CUDA去畸变、地图对齐、姿态高度补偿、启动与查看器|
|地图工具|`src/fw_map`|授权地图准备及有效性检查|

默认关闭回环、RViz、VINS预测辅助及轻量匹配；保留原FP32模型路径。
启动不自动回放bag或下载地图，GNSS／真值不输入默认定位或对齐链路。
**仍为研究代码，不提供适航、硬实时或安全关键飞行保证。**

## 获取当前版本

```bash
git clone --branch V0.3 https://github.com/yujiaran520/FW-VIG-FUSION.git
cd FW-VIG-FUSION
bash build_fw_vig_fusion.bash
source setup_fw_vig_fusion.bash
```

需要自行准备ROS 2 Humble、CUDA OpenCV、同ABI cv_bridge、Ceres等依赖，以及有权使用的ONNX权重与ORT CUDA库。
源码不携带数据集、GT、地图、模型二进制、编译产物或私人地图凭据；不自动下载这些资源。

## 本轮完整系统验证摘要

五条FGI × 三档score点数 × 两次反序完整1.0×回放，共30轮；原FP32、原CUDA单目＋IMU、默认UKF。

|点数|持续融合成功／10|VPS均值／P95 ms|
|---|---:|---:|
|1024|7|702.1／873.8|
|768|8|659.7／856.7|
|512|5|491.7／724.0|

768为本轮折中候选，不自动改为部署默认。60_4三档均失败；20次持续融合中13次绝对RMSE改善，
但全部20次10秒相对位移RMSE变差。仅初始化后传播不算持续融合成功；重复使用同五次飞行，
共享GPU及VINS变化限制因果解释。**不能宣称本版本全序列可靠融合或全面提高定位精度。**

## 版本与文档

- **[V0.3完整README与运行说明](https://github.com/yujiaran520/FW-VIG-FUSION/blob/V0.3/README.md)**
- [v0.3发布说明](https://github.com/yujiaran520/FW-VIG-FUSION/blob/V0.3/docs/v0.3.md)
- [验证摘要与已知限制](https://github.com/yujiaran520/FW-VIG-FUSION/blob/V0.3/docs/validation_v0.3.md)
- [仓库、目录与ROS包迁移](https://github.com/yujiaran520/FW-VIG-FUSION/blob/V0.3/docs/migration_v0.3.md)
- [V0.2历史版本](https://github.com/yujiaran520/FW-VIG-FUSION/tree/V0.2)：原平铺VINS，DRT-L/T＋无结构VI-BA修正移植。
- [V0.1](https://github.com/yujiaran520/FW-VIG-FUSION/tree/V0.1)／[V0](https://github.com/yujiaran520/FW-VIG-FUSION/tree/V0)：历史基线。

本地目录名不是Git身份；保留`.git`、更新`origin`后仍对应同一仓库。旧GitHub地址通常重定向，
但应更新自动化链接。旧分支及其旧目录布局保持历史事实，不强制改写。

## 来源与许可

基于HKUST VINS-Fusion及ROS 2移植，保留原作者署名与GPL-3.0许可。
DRT、第三方VI-BA、Sophus、SuperPoint、LightGlue与ONNX Runtime保留原名称和许可，
不因项目更名而获得额外权重分发授权。详见V0.3源码中的许可证与来源记录。
