#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <vector>

// Parallax diagnostics and experimental delayed admission. The 3a seed uses
// multiframe_svd instead. Coordinates are relative to the anchor camera.
namespace depth_geometry {
struct View {
    Eigen::Vector3d centre, ray;  // unit ray and centre in anchor axes
    Eigen::Matrix3d to_camera;
    Eigen::Vector2d uv;           // observed normalized image coordinates
};

inline double maxAngle(const std::vector<View>& v) {
    double a = 0.;
    for (const auto& x : v)
        a = std::max(a, std::atan2(v.front().ray.cross(x.ray).norm(), v.front().ray.dot(x.ray)));
    return a;
}

// Least-squares intersection of multi-view rays. Test the point actually
// passed to VINS (on the measured anchor ray), not just the free 3D fit.
inline bool fit(const std::vector<View>& v, double focal, double& depth, double max_reprojection_px = 3.) {
    if (v.size() < 4) return false;
    Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
    Eigen::Vector3d b = Eigen::Vector3d::Zero();
    for (const auto& x : v) {
        const Eigen::Matrix3d Q = Eigen::Matrix3d::Identity() - x.ray*x.ray.transpose();
        A += Q;
        b += Q*x.centre;
    }
    if (!A.allFinite() || !b.allFinite()) return false;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> ev(A, Eigen::EigenvaluesOnly);
    if (ev.info()!=Eigen::Success || ev.eigenvalues()[0] <= 1e-5*ev.eigenvalues()[2]) return false;
    const double z = A.ldlt().solve(b).z();
    if (!std::isfinite(z) || z < 0.1) return false;
    const Eigen::Vector3d p = Eigen::Vector3d(v.front().uv.x(), v.front().uv.y(), 1.) * z;
    double e2 = 0.;
    for (const auto& x : v) {
        const Eigen::Vector3d c = x.to_camera*(p-x.centre);
        if (!c.allFinite() || c.z() <= 0.1) return false;
        e2 += (c.hnormalized()-x.uv).squaredNorm();
    }
    if (!(focal*focal*e2 <= max_reprojection_px*max_reprojection_px*v.size())) return false;
    depth = z;
    return true;
}
}
