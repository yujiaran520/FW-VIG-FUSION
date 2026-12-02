# 启动入口

先在工作区根目录执行 `source setup_fw_vig_fusion.bash`。

| 入口 | 用途 |
|---|---|
| `start_fw_vig_fusion.py` | 启动配置中的定位节点，不播放 bag、不下载地图 |
| `show_fw_vps.py` | 显式回放已配置 bag 并显示匹配；`--with-fusion` 同时启动 VINS／UKF |
| `start_fw_vins.py` | 启动 VINS 及配置中显式开启的回环，输出到新目录 |

各入口支持 `--help`。公共逻辑位于 `src/fw_vig_fusion/fw_vig_fusion/`。
FGI 研究入口见 `run_fgi_vps_study.bash` 和 [FW-VPS 实验说明](../src/FW-VPS/experiments/README.md)。
构建入口仍在仓库根目录；根目录的 [`command.sh`](../command.sh) 是历版需求记录。
