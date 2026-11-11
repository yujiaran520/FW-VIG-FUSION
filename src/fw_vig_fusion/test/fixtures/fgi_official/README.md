# FGI官方标定回归文本

三份YAML从原开发工作区已下载FGI Masala数据附带的官方标定原字节复制，用于独立核对
发布的VINS相机内参、畸变、IMU外参及噪声语义；未改数值、方向或时间偏移。
原文件路径为`data/ROS1/FGI_Masala/{left_camera,right_camera,imu}.yaml`。

这不是新估计或合成标定，也不包含图像、IMU采样、轨迹、GNSS或真值序列。
保留原标定来源；SHA-256见同目录`source_sha256.json`。测试中的bag元数据与存储消息
另由明确的合成夹具生成，不能把合成夹具称作真实飞行回放。
