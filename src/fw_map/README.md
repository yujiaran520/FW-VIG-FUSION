# FW-VIG-FUSION 地图工具（fw_map）

参考地图工具库：

- `georeference.py`：检查米制投影 GeoTIFF，并将像素中心转换为局部米制坐标。
- `map_provider.py`：验证离线地图，或按明确授权和固定区域准备 Mapbox 缓存。

不提供定位节点，不订阅 GNSS、飞控或估计器话题。
定位由 [FW-VPS](../FW-VPS/README.md) 完成，统一入口见 [FW-VIG-FUSION](../fw_vig_fusion/README.md)。
像素转地面坐标使用 GeoTIFF 的完整仿射变换（含 GDAL 像素角点到像素中心的偏移）及地图原点；
输出是研究二的地理匹配参考坐标，图像落点到机体位置的补偿在 `vio_adapter.py` 完成。

Mapbox 凭据通过 `MAPBOX_ACCESS_TOKEN` 环境变量提供；发布配置保持空凭据。
下载要求 `download_approved: true`，受缓存期限、影像许可、区域和资源上限约束。
错误信息不输出请求 URL、token 或服务端正文；有效期检查不可绕过。

已有GeoTIFF中的`NGPS_MAP_*`是持久化格式字段，不是ROS包名；为保持缓存来源／有效期检查，
这些字段不随品牌重命名，也不改写现有地图。
