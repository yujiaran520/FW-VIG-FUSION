# FW-VINS-FUSION — 当前版本 v0.2

面向扑翼飞行机器人场景的视觉惯性定位研究项目，基于
[VINS-Fusion](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion)及ROS 2 Humble移植版。
**当前代码与完整主页位于 [`V0.2`](https://github.com/yujiaran520/FW-VINS-FUSION/tree/V0.2)。**
本`main`分支仅保留历史源码与版本导航，不是v0.2代码镜像；旧Gal(3)实验不再代表当前开发方向。

## 获取当前版本

```bash
git clone --branch V0.2 https://github.com/yujiaran520/FW-VINS-FUSION.git
# 已有仓库：git fetch origin && git switch V0.2
```

| 分支 | 定位 |
|---|---|
| [`V0.2`](https://github.com/yujiaran520/FW-VINS-FUSION/tree/V0.2) | 当前v0.2：经典中点基线＋DRT-L/T及第三方无结构VI-BA修正移植四模式 |
| [`V0.1`](https://github.com/yujiaran520/FW-VINS-FUSION/tree/V0.1) | 历史FWAF内联标定、连续时间噪声、CUDA前端与诊断基线 |
| [`V0`](https://github.com/yujiaran520/FW-VINS-FUSION/tree/V0) | 原始ROS 2兼容基线 |
| `main` | 历史源码与导航，不用于v0.2构建 |

`V1.1`、`V1.2`分支已退役删除；未强制改写历史提交。v0.2不合入旧V1.x的Gal(3)算法或噪声配置语义。

## v0.2重点

- 保留原SfM、VINS-Fusion经典中点及CPU有结构滑窗后端、单/双目基础功能。
- 官方固定DRT-L/T种子；可选第三方VI-BA修正移植，四种初始化模式，失败不回退SfM、不用GT选解。
- 动态11状态、真实四元数流形/自动求导、首位置/yaw规范、完整协方差置换、私有bias重积分和终态验收。
- 新初始化与实验性扑翼扩展均默认关闭；独立回环参数、来源许可证、数值/配置测试及单次完整轨迹评估工具。
- 不上传数据集、GT、构建/安装产物、缓存、论文PDF或大体积原始实验结果。

## 实验边界

EuRoC MH五序列×五方法，每个组合一次。24项执行完整确认，MH_04 / L＋VI-BA有轨迹但退出码缺失，
单独标记中断、不重跑。DRT-L-only为2/5交接；L＋BA局部ATE为4/5条改善，排除中断项后3/4。
MH_03新法均更差，明显收益集中于MH_05；不能宣称全面优于SfM、初始化精度无条件更高或扑翼实机可靠。

## 文档

- [v0.2构建与运行主页](https://github.com/yujiaran520/FW-VINS-FUSION/blob/V0.2/README.md)
- [更新记录](https://github.com/yujiaran520/FW-VINS-FUSION/blob/V0.2/CHANGELOG.md)
- [发布说明](https://github.com/yujiaran520/FW-VINS-FUSION/blob/V0.2/docs/v0.2.md)
- [发布验证范围](https://github.com/yujiaran520/FW-VINS-FUSION/blob/V0.2/docs/validation_v0.2.md)
- [EuRoC单次对照摘要](https://github.com/yujiaran520/FW-VINS-FUSION/blob/V0.2/docs/euroc_mh_v0.2.md)
- [初始化参数与移植边界](https://github.com/yujiaran520/FW-VINS-FUSION/blob/V0.2/vins/docs/structureless_initialization.md)
- [第三方来源与必要修正](https://github.com/yujiaran520/FW-VINS-FUSION/blob/V0.2/vins/third_party/structureless_vi_ba/PORTING.md)

## 许可与免责声明

遵循[GPL-3.0](LICENCE)，保留VINS-Fusion、ROS 2移植版及第三方组件的版权和各自许可证。
第三方VI-BA不是已确认的论文作者官方实现，本项目为修正移植，不宣称严格复现论文。
软件按原样提供，仅用于研究；不附带定位精度、适航或安全保证，不应直接用于安全关键飞行。
