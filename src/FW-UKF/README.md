# FW-UKF

FW-VIG-FUSION's horizontal filter, ROS package `fw_ukf`, executable `fw_ukf_node`.
`FwUkfFilter` implements the fusion core and `FwUkfNode` owns ROS transport.
State is **horizontal** and expressed in **local meters**.

## Behavior

- **State (4D):** `x`, `y`, `vx`, `vy` : local frame, meters and m/s. No IMU, attitude, or Z in the filter.
- **Initialization:** The first mature VPS fix bootstraps position. Velocity comes from the latest queued VIO observation at or before that fix, within `sensor_timeout_s`, or is initialized to zero. Position and velocity covariance come from the VPS fix and the configured velocity prior, respectively.
- **VIO** (`/odometry/vio`): velocity only by default; `vio_fuse_position: true` also uses horizontal position. The queue sorts by acquisition stamp; VIO comes first when both sources have the same queued stamp.
- **VPS** (`/odometry/vps`): absolute **xy**, with an optional **Mahalanobis gate** (`vps_chi2_threshold`) after bootstrap. Each queued fix is consumed once; the node does not synthesize intermediate VPS observations.
- **Output:** `/topic/sensor/odom_state`: horizontal pose and twist, stamped at the latest accepted measurement's original epoch. `z` and orientation are placeholders. FGI remaps the output to `/fused/odometry`, and feeds the VIO input from `/odometry/vio_ukf`.

## Parameters (`params/fw_ukf.yaml`)

- `frequency`: wall-timer rate for publishing and draining the measurement queue (10 Hz for the standalone launch YAML, 20 Hz in FGI).
- `measurement_delay_s` / `sensor_timeout_s`: measured on the ROS clock. Observations mature after the reorder wait; timestamps older than the accepted state are rejected. When bag time stops advancing, the wall timer does not make queued observations mature.
- `max_queue_size`: hard bound on the measurement count. When full, the incoming observation is dropped.
- `vps_soft_frames`: must remain 1; repeated synthetic updates are not supported.
- `vps_chi2_threshold` : chi^2 on innovation; set **0** to disable.
- `process_noise_covariance` / `initial_estimate_covariance` : **4×4** matrices.
- `base_link_frame`, `odom_frame`: both identify the map-axis velocity frame. No TF, IMU, altitude or attitude fusion.

See [research goals and evidence](../../改进目标与进度.md) for FGI results and the outstanding flapping-wing validation.

## Reference

Original 15D fork: https://github.com/rummanwaqar
