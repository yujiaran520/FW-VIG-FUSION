# FGI Masala camera + IMU configurations

This is a new dataset configuration, not a copy of the FWAF device setup.
No existing VINS source or FWAF/EuRoC calibration was overwritten.

Source: `data/ROS1/FGI_Masala/{left_camera,right_camera,imu}.yaml`, from
[FGI Masala 2021](https://doi.org/10.23729/f4c5d2d0-eddb-40a1-89ce-601c252dab35), CC BY 4.0.
Cite George et al., *Drones* 2023, 7(1), 36, https://doi.org/10.3390/drones7010036.

- Raw mono8 images: 612x512, approximately16Hz, **not rectified**.
- Left/right topics: `/left/downsample_raw`, `/right/downsample_raw`.
- IMU: `/imu/imu/data`, approximately100Hz in aggregate, m/s² and rad/s unchanged.
- Camera `T_BS` maps sensor to body; IMU `T_BS` is identity. Thus the VINS
  `body_T_cam` matrices equal the published camera `T_BS`, without another inverse.
- Stereo baseline is approximately0.30025m. Nonzero raw-image distortion is retained.
- Published IMU densities are used with `imu_noise_is_density: 1`.
- `td: 0` is an initial assumption: the download does not provide a calibrated
  camera-IMU time offset. It is not a claim of verified hardware synchronization.
- Gravity magnitude9.81 is a conventional initial setting, not a local measurement.
- Flapping preintegration, structureless initialization, multi-frame SVD, custom
  sliding-window losses and loop closure are disabled by the presets or code defaults.
  When structureless initialization is enabled in the monocular preset, dynamic
  initialization runs first, with static fallback enabled by default.
- `fgi_stereo_imu.yaml` writes to `results/FGI_Masala/60_2/vins`; the integrated
  `fgi_mono_imu_gpu.yaml` uses `results/FGI_Masala/60_2/vins_mono_gpu`.
  The fusion viewer resolves the latter under its isolated VINS working directory.

The data retains original sensor values and acquisition/record timestamps.
`fgi_mono_imu_gpu.yaml` uses shared CUDA-undistorted left images; raw and output
camera models remain separate to prevent double distortion correction.
Map alignment and ground-point compensation are configured in `fw_vig_fusion`;
this calibration alone is not a localization-accuracy guarantee.
