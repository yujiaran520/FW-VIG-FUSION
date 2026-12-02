#include "../src/estimator/backend_options.h"
#include "../src/estimator/feature_manager.h"

#include <cmath>
#include <iostream>

int main()
{
    STEREO = 0;
    NUM_OF_CAM = 1;
    FOCAL_LENGTH = 460.;
    INIT_DEPTH = 5.;
    const double prior = 7.;
    const double truth = 10.;
    Matrix3d rotations[4], camera_rotation[] = {Matrix3d::Identity()};
    Vector3d positions[4], camera_offset[] = {Vector3d::Zero()};

    FeatureManager manager(rotations);
    manager.feature.emplace_back(1, 0);
    auto &track = manager.feature.back();
    track.estimated_depth = prior;
    for (int i = 0; i < 4; ++i) {
        rotations[i].setIdentity();
        const double baseline = .2 * i;
        positions[i] = Vector3d(baseline, 0., 0.);
        Eigen::Matrix<double, 7, 1> measurement = Eigen::Matrix<double, 7, 1>::Zero();
        // One observation is consistent with a wrong two-view depth of 2 m.
        measurement.head<3>() = Vector3d(-baseline / (i == 1 ? 2. : truth), 0., 1.);
        track.feature_per_frame.emplace_back(measurement, 0.);
    }

    manager.triangulate(3, positions, rotations, camera_offset, camera_rotation);
    if (track.estimated_depth != prior || track.multiframe_svd_tried)
        return 1;

    manager.triangulate(3, positions, rotations, camera_offset, camera_rotation, true);
    if (std::abs(track.estimated_depth - truth) > 1e-10 ||
        manager.getFeatureCount() != 1 || manager.depthStats.svd_attempts != 1 ||
        manager.depthStats.svd_depth_changes != 1 || track.feature_per_frame.size() != 4)
        return 2;

    manager.triangulate(3, positions, rotations, camera_offset, camera_rotation, true);
    if (manager.depthStats.svd_attempts != 0)
        return 3;

    track.solve_flag = 1;  // A depth supplied and accepted at handoff.
    track.multiframe_svd_tried = false;
    track.estimated_depth = prior;
    manager.triangulate(3, positions, rotations, camera_offset, camera_rotation, true);
    if (track.estimated_depth != prior || track.multiframe_svd_tried)
        return 4;

    track.solve_flag = 0;
    backend_options.multiframe_svd.min_ray_cross_sq = 1.;
    manager.triangulate(3, positions, rotations, camera_offset, camera_rotation, true);
    if (track.estimated_depth != prior || !track.multiframe_svd_tried ||
        manager.depthStats.svd_depth_changes != 0)
        return 5;

    track.multiframe_svd_tried = false;
    backend_options.multiframe_svd = MultiframeSvdOptions{};
    backend_options.multiframe_svd.min_depth_m = 11.;
    manager.triangulate(3, positions, rotations, camera_offset, camera_rotation, true);
    if (track.estimated_depth != INIT_DEPTH || manager.getFeatureCount() != 1)
        return 6;

    std::cout << "SVD seed, one-shot eligibility, handoff depth and fallback passed.\n";
}
