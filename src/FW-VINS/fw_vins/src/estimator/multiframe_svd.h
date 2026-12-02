// Multi-frame depth initialization adapted from the project's ROS1 VINS-Fusion
// FeatureManager::triangulateMultiFrame (GPL-3.0), for mono tracks entering BA.
#pragma once

#include "backend_options.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace multiframe_svd {

struct View {
    Eigen::Matrix3d rotation;     // Anchor camera to this camera.
    Eigen::Vector3d translation;
    Eigen::Vector3d ray;         // Divided by its z component.
};

struct Score {
    double cost = 0.;
    std::vector<int> inliers;
};

// Anchor-frame point = depth * anchor_ray. The returned depth is only a BA
// initial value; the inlier set is not used to remove any BA observations.
inline double fit(const std::vector<View> &views, double prior, double focal, const MultiframeSvdOptions &options)
{
    if (views.empty())
        return prior;

    const double depth_min = options.min_depth_m;
    const double threshold = options.reprojection_px / focal;
    const double limit = threshold * threshold;
    const auto &anchor = views.front().ray;
    const bool prior_valid = std::isfinite(prior) && prior > depth_min;
    constexpr double cost_tolerance = 1e-15;

    const auto score = [&](double depth) {
        Score result;
        result.inliers.reserve(views.size());
        const Eigen::Vector3d point = anchor * depth;
        for (size_t i = 0; i < views.size(); ++i) {
            const auto &view = views[i];
            const Eigen::Vector3d p = view.rotation * point + view.translation;
            double error = limit;
            if (p.allFinite() && p.z() > depth_min) {
                const double reprojection = (p.hnormalized() - view.ray.hnormalized()).squaredNorm();
                if (std::isfinite(reprojection)) {
                    error = std::min(reprojection, limit);
                    if (reprojection <= limit)
                        result.inliers.push_back(i);
                }
            }
            result.cost += error;
        }
        return result;
    };

    // Compare candidates by inlier count, truncated reprojection cost, then ray geometry.
    double best = prior_valid ? prior : -1.;
    Score best_score = prior_valid ? score(prior) : Score{};
    double best_condition = 0., pair_depth = -1., pair_condition = -1.;
    std::vector<Eigen::Vector3d> coefficients(views.size()), rhs(views.size());
    std::vector<double> conditions(views.size(), 0.);
    // ray_j × (R_ji * ray_i * depth + t_ji) = 0.
    for (size_t i = 1; i < views.size(); ++i) {
        const auto &view = views[i];
        coefficients[i] = view.ray.cross(view.rotation * anchor);
        rhs[i] = -view.ray.cross(view.translation);
        const double condition = coefficients[i].squaredNorm();
        if (!std::isfinite(condition) || condition <= options.min_ray_cross_sq || !rhs[i].allFinite())
            continue;
        conditions[i] = condition;
        const double depth = coefficients[i].dot(rhs[i]) / condition;
        const Eigen::Vector3d point = view.rotation * (anchor * depth) + view.translation;
        if (!std::isfinite(depth) || depth <= depth_min || !point.allFinite() || point.z() <= depth_min)
            continue;
        if (condition > pair_condition) {
            pair_condition = condition;
            pair_depth = depth;
        }
        auto candidate = score(depth);
        const bool tied = candidate.inliers.size() == best_score.inliers.size();
        if (best < 0. || candidate.inliers.size() > best_score.inliers.size() ||
            (tied && (candidate.cost < best_score.cost - cost_tolerance ||
                      (std::abs(candidate.cost - best_score.cost) <= cost_tolerance && condition > best_condition)))) {
            best = depth;
            best_score = std::move(candidate);
            best_condition = condition;
        }
    }

    // Refit at most twice from the current non-anchor inliers, then re-score.
    for (int pass = 0; pass < 2 && best_score.inliers.size() >= 3; ++pass) {
        Eigen::MatrixXd a(3 * best_score.inliers.size(), 1);
        Eigen::VectorXd b(a.rows());
        int row = 0;
        for (int i : best_score.inliers) {
            if (conditions[i] == 0.)
                continue;
            a.block<3, 1>(row, 0) = coefficients[i];
            b.segment<3>(row) = rhs[i];
            row += 3;
        }
        if (row < 6)
            break;
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(a.topRows(row), Eigen::ComputeThinU | Eigen::ComputeThinV);
        const double sigma = svd.singularValues()[0];
        if (!std::isfinite(sigma) || sigma <= 1e-12)
            break;
        const double depth = svd.solve(b.head(row))[0];
        if (!std::isfinite(depth) || depth <= depth_min)
            break;
        auto refined = score(depth);
        if (refined.inliers.size() < best_score.inliers.size() ||
            (refined.inliers.size() == best_score.inliers.size() && refined.cost > best_score.cost + cost_tolerance))
            break;
        best = depth;
        best_score = std::move(refined);
    }

    if (best_score.inliers.size() >= 2)
        return best;
    return prior_valid ? prior : pair_depth;
}
} // namespace multiframe_svd
