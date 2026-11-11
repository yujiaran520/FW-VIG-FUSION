# FW-UKF

FW-VIG-FUSION's horizontal filter, ROS package `fw_ukf`, executable `fw_ukf_node`.
`FwUkfFilter` implements the fusion core and `FwUkfNode` owns ROS transport.
State is **horizontal** and expressed in **local meters**.

## Behavior

- **State (4D):** `x`, `y`, `vx`, `vy` : local frame, meters and m/s. No IMU, attitude, or Z in the filter.
- **Initialization:** First **`/odometry/vps`** message triggers a **bootstrap** with position from VPS and velocity from the latest VIO twist (or zero if none yet). No IMU required.
- **VIO** (`/odometry/vio`): velocity only by default; `vio_fuse_position: true` also uses horizontal position. Queue time-ordered.
- **VPS** (`/odometry/vps`): absolute **xy** with an optional **Mahalanobis gate** (`vps_chi2_threshold`). Each fix is applied once; no synthetic intermediate observations.
- **Output:** `/topic/sensor/odom_state` : horizontal pose + twist; `z` and orientation are placeholders (identity quaternion); fuse heading/altitude outside this node per plan.

## Parameters (`params/fw_ukf.yaml`)

- `frequency` : timer rate for publishing and draining the measurement queue.
- `measurement_delay_s` / `sensor_timeout_s`: finite reordering window and output timeout; late observations are rejected, not replayed backwards.
- `vps_soft_frames`: must remain 1; repeated synthetic updates are not supported.
- `vps_chi2_threshold` : chi^2 on innovation; set **0** to disable.
- `process_noise_covariance` / `initial_estimate_covariance` : **4×4** matrices.
- `base_link_frame`, `odom_frame`: both identify the map-axis velocity frame. No TF, IMU, altitude or attitude fusion.

## Reference

Original 15D fork: https://github.com/rummanwaqar
