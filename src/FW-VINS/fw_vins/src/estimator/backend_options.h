#pragma once

enum class LossType { None, Huber, Cauchy, SoftL1 };

struct LossOptions {
    LossType type = LossType::Huber;
    double scale = 1.;  // In units of the weighted residual block norm.
};

struct MultiframeSvdOptions {
    bool enabled = false;
    double reprojection_px = 3.;
    double min_depth_m = .1;
    double min_ray_cross_sq = 1e-8;
};

struct BackendOptions {
    MultiframeSvdOptions multiframe_svd;
    bool loss_enabled = false;
    LossOptions imu_loss, visual_loss;

    bool usesImuLoss() const { return loss_enabled && imu_loss.type != LossType::None; }
};
extern BackendOptions backend_options;
