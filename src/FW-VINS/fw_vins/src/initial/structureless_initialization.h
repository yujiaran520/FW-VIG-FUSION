#pragma once

// Official DRT-L/T seeds + audited BurhanMuhyiddin structureless VI-BA port.
// See third_party/structureless_vi_ba/PORTING.md for required numerical fixes.
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <array>
#include <map>
#include <string>
#include <vector>
#include <limits>

class IntegrationBase;

namespace structureless {
struct Options {
    bool enabled = false, refine = true, diagnostics = true, reject_clipped_imu = true;
    bool static_fallback = false; // Try a stationary IMU anchor only after the dynamic attempt fails.
    double static_window_s = 2., static_max_disparity_px = 10., static_accel_std_thresh = 1.5;
    double static_seed_max_age_s = 4.;
    int static_min_tracks = 15;
    int drt_mode = 0; // 0: DRT-L (loosely coupled), 1: DRT-T (tightly coupled)
    int min_tracks = 30, min_pair_tracks = 15;
    int iterations = 1000, relinearizations = 3;
    double min_span_s = .5, max_span_s = 5.;
    double min_parallax_px = 1.5, min_baseline_m = .005, pixel_sigma = 1.5;
    double solver_time_s = .5, huber_sigma = 1.;
    double function_tolerance = 1e-20, gradient_tolerance = 1e-20, parameter_tolerance = 1e-20;
    double min_condition_ratio = 1e-6, max_visual_rms = 3., max_imu_rms = 5.;
    double min_depth_fraction = .6, max_speed_mps = 30.;
    double max_acc_bias = 2.5, max_gyr_bias = 1.;
    // Reintegrate when the correction exceeds these values; NOT physical bias gates.
    double max_acc_bias_step = .2, max_gyr_bias_step = .02;
    void validate() const;
};
extern Options options;
inline const char *seedBackend(const Options &o) { return o.drt_mode==0?"official_drt_l":"official_drt_t"; }
inline const char *refinementBackend() { return "burhan_viba_port"; }
void readOptions(const cv::FileStorage &settings);

struct Observation { int frame; Eigen::Vector3d point; };
struct Track { int id; std::vector<Observation> observations; };
struct State {
    std::array<double,3> p{{0.,0.,0.}};
    std::array<double,4> q{{0.,0.,0.,1.}}; // Eigen/Ceres xyzw, actual quaternion manifold
    std::array<double,9> sb{{0.,0.,0.,0.,0.,0.,0.,0.,0.}};
    Eigen::Vector3d position() const { return Eigen::Map<const Eigen::Vector3d>(p.data()); }
    Eigen::Quaterniond rotation() const { return Eigen::Map<const Eigen::Quaterniond>(q.data()); }
    Eigen::Vector3d velocity() const { return Eigen::Map<const Eigen::Vector3d>(sb.data()); }
    Eigen::Vector3d ba() const { return Eigen::Map<const Eigen::Vector3d>(sb.data()+3); }
    Eigen::Vector3d bg() const { return Eigen::Map<const Eigen::Vector3d>(sb.data()+6); }
};
struct Input {
    std::vector<double> times;
    std::vector<Track> tracks;
    std::vector<const IntegrationBase*> intervals; // interval k spans times[k] -> times[k+1]
    Eigen::Matrix3d camera_rotation = Eigen::Matrix3d::Identity(); // imu_R_camera
    Eigen::Vector3d camera_translation = Eigen::Vector3d::Zero(); // imu_p_camera
    Eigen::Matrix<double,6,1> clipping_limits = Eigen::Matrix<double,6,1>::Zero();
    double gravity_norm = 9.81, focal_length = 460.;
};
struct Result {
    bool success = false;
    // Independent scientific scoring MUST NOT be gated by engineering acceptance.
    bool seed_solved = false, refinement_solved = false;
    std::string stage = "input", reason = "not_started", solver_message;
    std::string dynamic_rejection, static_status;
    double static_ms = 0., static_seed_time = std::numeric_limits<double>::quiet_NaN();
    int static_valid_depths = 0;
    std::vector<State> states;
    Eigen::Vector3d gravity = Eigen::Vector3d::Zero(); // VINS positive g: p'' = R*f - g
    std::map<int,double> depths; // first camera observation z depth, populated only at handoff
    int tracks = 0, pairs = 0, valid_depths = 0, solver_iterations = 0;
    // Original API does not expose separate gyro time, visual scale or seed
    // condition proxies. Do not report manufactured zero measurements.
    double scale = std::numeric_limits<double>::quiet_NaN();
    double translation_condition = std::numeric_limits<double>::quiet_NaN();
    double alignment_condition = std::numeric_limits<double>::quiet_NaN(), data_condition = 0.;
    double gyro_ms = std::numeric_limits<double>::quiet_NaN(), seed_ms = 0., refinement_ms = 0., total_ms = 0.;
    double seed_gravity_input_norm = 0., seed_gravity_projection_mps2 = 0.;
    double visual_rms = 0., imu_rms = 0.;
    Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
    int gyro_passes = 0, joint_passes = 0;
    int solver_termination = -1;
    bool native_converged = false;
    double gyro_step = 0., acc_step = 0., joint_gyr_step = 0.;
};

// All input measurements/preintegrations are immutable. No state is committed on failure.
class StaticInitializer;
Result initialize(const Input &input, const Options &settings, StaticInitializer *fallback = nullptr,
                  const Input *chronological_window = nullptr);
} // namespace structureless
