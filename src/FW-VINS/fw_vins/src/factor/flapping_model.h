#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <array>
#include <deque>
#include <memory>
#include <vector>

// Single-harmonic midpoint model; interval-local coefficients and boundary AR(1).
// No ROS dependency: this model is also exercised by the standalone tests.
namespace flapping {
using V6 = Eigen::Matrix<double, 6, 1>;
using V12 = Eigen::Matrix<double, 12, 1>;
using M9 = Eigen::Matrix<double, 9, 9>;
using J18 = Eigen::Matrix<double, 9, 18>;

struct Options {
    bool enabled = false;
    double frequency_hz = 0.; // 0: online spectral candidate, not certified wing frequency
    double observer_window_s = 2.; // also the boundary coefficient decay time
    double min_frequency_hz = 2.;
    double max_frequency_hz = 30.;
    // Symmetric SI hard-clipping limits [acc_xyz, gyr_xyz]. 0 disables classification.
    V6 clipping_limits = V6::Zero();
    double clipping_excess_prior_scale = 0.5; // latent excess std / confirmed axis limit
    double nuisance_fraction = 0.05; // stationary coefficient prior std / observed amplitude
    // Ablation only: false marginalizes normal boundary noise separately in each interval.
    // Clipped samples remain explicit and shared, so this is not a complete graph decoupling.
    bool shared_boundary_samples = true;
    void validate() const;
};
extern Options options;

Eigen::Matrix3d skew(const Eigen::Vector3d &v);
Eigen::Quaterniond exp(const Eigen::Vector3d &v);
Eigen::Vector3d log(const Eigen::Quaterniond &q);
Eigen::Matrix3d rightJacobian(const Eigen::Vector3d &v);
double logPhi(double x);

struct Raw {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    double time = 0.;
    V6 value = V6::Zero(), variance = V6::Ones();
    std::array<int, 6> clipped{{0,0,0,0,0,0}};
    // Normal axis: true input subtracts this measurement-noise variable.
    // Clipped axis: pre-noise output = platform + clipping_sign * this excess.
    // Excess is signed and may be negative; do not constrain it to be nonnegative.
    double latent_correction[6] = {};
    bool boundary = false; // this raw sample participates in an image boundary
};
struct Endpoint {
    double time = 0.;
    std::array<std::shared_ptr<Raw>, 2> raw;
    std::array<double, 2> weight{{1.,0.}};
    V6 measured() const; // interpolation of measured values, before bias/periodic correction
};
Endpoint endpoint(const std::shared_ptr<Raw> &raw);
Endpoint interpolate(const std::shared_ptr<Raw> &left, const std::shared_ptr<Raw> &right, double time);

struct Profile {
    double frequency = 0., confidence = 0., period = 0.;
    int range_conflicts = 0;
    V6 amplitude = V6::Zero(); // fitted spectral amplitude, NOT a noise calibration or strict bound
};
class Observer {
public:
    void reset();
    std::shared_ptr<Raw> observe(double time, const V6 &value, const V6 &noise, bool density);
    Profile profile() const { return profile_; }
    void update(); // bounded spectral bank, called by backend at most once per second
private:
    std::deque<std::shared_ptr<Raw>> history_;
    Profile profile_;
    double last_update_ = -1., last_time_ = -1.;
    double candidate_ = 0.;
    int stable_ = 0;
    std::array<bool,6> range_valid_{{true,true,true,true,true,true}};
};

// Coefficients per sensor: [cos_xyz, sin_xyz], referenced to the interval start.
Eigen::Matrix<double, 6, 12> basis(double frequency, double relative_time);
Eigen::Matrix<double, 12, 12> transition(double frequency, double duration);
Eigen::Matrix<double, 12, 12> coefficientTransition(double frequency, double duration);

class Preintegration {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Preintegration(const Endpoint &start, const Profile &profile,
                   const Eigen::Vector3d &ba, const Eigen::Vector3d &bg, const V12 &z);
    void append(const Endpoint &sample);
    void rebuild(const Eigen::Vector3d &ba, const Eigen::Vector3d &bg, const V12 &z);
    void linearize();
    V6 input(const Endpoint &sample, const V12 &z) const;
    std::vector<Endpoint> samples;
    Profile profile;
    Eigen::Vector3d ba, bg, dp = Eigen::Vector3d::Zero(), dv = Eigen::Vector3d::Zero();
    Eigen::Quaterniond dq = Eigen::Quaterniond::Identity();
    V12 z = V12::Zero();
    J18 jacobian = J18::Zero(); // rows [p,theta,v], columns [ba,bg,cos/sin coefficients]
    // Conditional on explicit sample variables; not final state confidence.
    M9 covariance = M9::Zero(), sqrt_info = M9::Zero();
    // Includes both image-boundary samples and any raw sample with a clipped axis.
    std::vector<std::shared_ptr<Raw>> explicit_samples;
    std::vector<Eigen::Matrix<double,9,6>> sample_jacobians;
    std::vector<V6> sample_linearization_points;
    std::vector<std::shared_ptr<Raw>> clipped;
    bool dirty = true, valid = false;
    double duration() const { return samples.back().time - samples.front().time; }
    int clippedAxes() const;
};
} // namespace flapping
