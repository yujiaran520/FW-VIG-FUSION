# v0.3命名与仓库迁移

## 名称对应

|旧名称／布局|v0.3|
|---|---|
|总仓库`yujiaran520/FW-VINS-FUSION`|`yujiaran520/FW-VIG-FUSION`|
|本地发布目录`~/Desktop/FW-VINS-FUSION`|`~/Desktop/FW-VIG-FUSION`|
|原VINS源码根目录`vins/`|`src/FW-VINS/fw_vins/`|
|原VINS ROS包`vins`、入口`vins_node`|`fw_vins`、`fw_vins_node`|
|原`loop_fusion`／`global_fusion`|`fw_loop_fusion`／`fw_global_fusion`|
|新增地图匹配模块|`FW-VPS`／`fw_vps`|
|新增水平融合模块|`FW-UKF`／`fw_ukf`|
|总启动、共享几何与查看器|`fw_vig_fusion`|

`V0.3`从原`V0.2`历史创建，不重写或强制推送旧分支。源码由开发工作区已重构版本同步，
不把原FW-VINS单独误作为整个融合系统。第三方算法名与历史文档保留原名称，不批量替换署名。

## GitHub与本地对应关系

GitHub仓库改名通常保留issues、提交、分支与旧地址重定向，但不应长期依赖重定向。
仓库目录名不是Git身份：完整保留`.git`并更新`origin`，本地提交与远程分支仍对应同一历史。
若将来有人重新使用旧仓库名，旧重定向可能失效。外部Pages、CI、徽章与第三方集成须另行核查。

```bash
# 以下示例在尚未迁移的另一个本地克隆上使用；不要重复移动已改名目录。
mv ~/Desktop/FW-VINS-FUSION ~/Desktop/FW-VIG-FUSION
cd ~/Desktop/FW-VIG-FUSION
git remote set-url origin https://github.com/yujiaran520/FW-VIG-FUSION.git
git fetch origin
git switch V0.3
```

旧版本分支保持其原目录结构和旧文档，作为历史事实。`main`仍为默认分支，现已同步完整v0.3源码，
与`V0.3`发布分支保持一致，不再只是导航页。本次通过合并提交保留原main与V0.x两条历史，
合并后的生产代码以V0.3为准，不混入旧main估计器实现，不强制推送或重写旧提交。
旧版本代码应按旧分支的构建方式使用，不混用v0.3的overlay。

## 构建、配置与数据

- 开新终端重新source `setup_fw_vig_fusion.bash`；不要继续使用旧`setup_vins.bash`或旧ROS包名。
- 新构建使用`build/fw-vig-fusion`、`install/fw-vig-fusion`，旧CMake缓存内含绝对路径，不能随目录改名直接复用。
- 不删除旧build／install或用户结果；已有本地构建产物不作为新版本验证依据。
- 发布配置保持通用／传统／ONNX分组与原数值门限，只清空私人凭据并关闭下载批准。
- 默认仍是传统后端，不因研究推荐而自动改成768点ONNX；用显式配置选择研究设置。
- 依赖、模型、地图与bag应按README单独准备，授权地图不能绕过有效期检查。
- 实际开发数据、历史研究及原始传感器／标定保留在原工作区，不搬入源码仓库。
