#pragma once
// No VINS/DRT implementation headers cross this boundary: their legacy globals
// and FeaturePerFrame classes are incompatible.
#include <Eigen/Geometry>
#include <vector>
#include <string>

namespace drt_seed_core {
struct Observation {int id,frame;Eigen::Vector3d bearing;};
struct Sample {double dt;Eigen::Vector3d acceleration,gyro;};
struct Window {
    bool tightly_coupled=false;
    std::vector<double> times;
    std::vector<Observation> observations;
    std::vector<std::vector<Sample>> intervals; // already midpoint samples
    Eigen::Matrix3d camera_rotation;
    Eigen::Vector3d camera_translation;
    double gravity_norm,acc_noise,gyr_noise,acc_walk,gyr_walk;
};
struct Candidate {
    bool solved=false;
    std::string reason="upstream_returned_false";
    std::vector<Eigen::Vector3d> positions,velocities;
    std::vector<Eigen::Matrix3d> rotations;
    Eigen::Vector3d gravity=Eigen::Vector3d::Zero(),ba=Eigen::Vector3d::Zero(),bg=Eigen::Vector3d::Zero();
};
Candidate solve(const Window &input);
}
