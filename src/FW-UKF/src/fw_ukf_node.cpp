#include "fw_ukf/node/fw_ukf_node.h"

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <sstream>
#include <iomanip>

using std::placeholders::_1;

FwUkfNode::FwUkfNode(const rclcpp::NodeOptions& options)
    : Node("fw_ukf_node", options), filter_(1.0, 2, 0),
      base_link_frame_("map"), odom_frame_("map") {
  loadParams();
  filter_.setInitialCovariance(params_.initialCov);
  filter_.setProcessNoise(params_.processNoiseCov);
  odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("/topic/sensor/odom_state", 60);
  diagnostics_pub_ = create_publisher<std_msgs::msg::String>("/fw_vig_fusion/ukf_diagnostics", 200);
  vio_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/odometry/vio", 100, std::bind(&FwUkfNode::vioCallback, this, _1));
  vps_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/odometry/vps", 20, std::bind(&FwUkfNode::vpsCallback, this, _1));
  reset_sub_ = create_subscription<std_msgs::msg::Bool>(
      "/fw_vig_fusion/reset", 10, [this](std_msgs::msg::Bool::SharedPtr msg) {
        if (msg->data) reset();
      });
  last_expected = now();
  update_timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / params_.frequency),
      std::bind(&FwUkfNode::update, this));
  RCLCPP_INFO(get_logger(), "FW-UKF ready; VIO %s, finite reorder window %.2fs",
              params_.vio_fuse_position ? "position+velocity" : "velocity only",
              params_.measurement_delay_s);
}

void FwUkfNode::reset() {
  clearMeasurementQueue();
  filter_.reset();
  filter_origin_ns_ = last_measurement_stamp_ns_ = 0;
  bootstrap_velocity_.setZero();
  bootstrap_velocity_stamp_ns_ = -1;
}

void FwUkfNode::diagnose(const char* result, double stamp, int type) {
  std::ostringstream data;
  data << std::setprecision(17) << "{\"result\":\"" << result << "\",\"stamp\":" << stamp
       << ",\"measurement_type\":" << type << ",\"queue_size\":" << measurement_queue_.size() << "}";
  std_msgs::msg::String message;
  message.data = data.str();
  diagnostics_pub_->publish(message);
}

void FwUkfNode::update() {
  const auto current = now();
  if (current < last_expected) {
    RCLCPP_WARN(get_logger(), "ROS clock moved backwards; resetting horizontal filter");
    reset();
  }
  last_expected = current;
  // Work in acquisition order. The wall timer only drains/publishes; ROS time
  // controls when a measurement is mature and when the estimate goes stale.
  const int64_t now_ns = current.nanoseconds();
  while (!measurement_queue_.empty()) {
    auto z = measurement_queue_.top();
    if ((now_ns - z->stamp_ns) * 1e-9 < params_.measurement_delay_s) break;
    measurement_queue_.pop();
    const double stamp_s = z->stamp_ns * 1e-9;
    if (filter_.isInitialized() && z->stamp_ns < last_measurement_stamp_ns_) {
      diagnose("late_rejected", stamp_s, z->type);
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "Dropping late measurement outside reorder window");
      continue;
    }
    if (!filter_.isInitialized()) {
      if (z->type != MeasurementTypeVps) {
        // Cache from the sorted queue, so fresher arrivals cannot hide the
        // most recent eligible VIO velocity at the first VPS acquisition.
        bootstrap_velocity_ = z->measurement.tail<2>();
        bootstrap_velocity_stamp_ns_ = z->stamp_ns;
        diagnose("waiting_for_vps_bootstrap", stamp_s, z->type);
        continue;
      }
      Measurement boot(STATE_SIZE);
      boot.type = MeasurementTypeBootstrap;
      boot.measurement.setZero();
      boot.measurement.head<2>() = z->measurement;
      if (bootstrap_velocity_stamp_ns_ >= 0 &&
          (z->stamp_ns - bootstrap_velocity_stamp_ns_) * 1e-9 < params_.sensor_timeout_s) {
        boot.measurement.tail<2>() = bootstrap_velocity_;
      }
      // VPS supplies position covariance; the velocity prior is independent.
      boot.covariance.setZero();
      boot.covariance.topLeftCorner<2, 2>() = z->covariance;
      boot.covariance.bottomRightCorner<2, 2>() = params_.initialCov.bottomRightCorner<2, 2>();
      filter_origin_ns_ = last_measurement_stamp_ns_ = z->stamp_ns;
      filter_.processMeasurement(boot);
      diagnose("bootstrap", stamp_s, z->type);
      continue;
    }
    // Subtract the epoch at integer precision before the core uses seconds.
    z->time = (z->stamp_ns - filter_origin_ns_) * 1e-9;
    if (z->type == MeasurementTypeVps && params_.vps_chi2_threshold > 0.0) {
      const double dt = z->time - filter_.getLastMeasurementTime();
      Eigen::Matrix4d F = Eigen::Matrix4d::Identity();
      F(0, 2) = F(1, 3) = dt;
      const Eigen::Vector4d predicted = F * filter_.getState();
      const Eigen::Matrix4d P = F * filter_.getCovariance() * F.transpose() +
          params_.processNoiseCov * dt;
      const Eigen::Vector2d innovation = z->measurement - predicted.head<2>();
      const Eigen::Matrix2d S = P.block<2, 2>(0, 0) + z->covariance;
      const double d2 = innovation.dot(S.ldlt().solve(innovation));
      if (!std::isfinite(d2) || d2 > params_.vps_chi2_threshold) {
        diagnose("innovation_rejected", stamp_s, z->type);
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                             "VPS chi2 reject: d2=%.3f", d2);
        continue;
      }
    }
    filter_.processMeasurement(*z);
    last_measurement_stamp_ns_ = z->stamp_ns;
    diagnose("accepted", stamp_s, z->type);
  }
  if (filter_.isInitialized() &&
      (now_ns - last_measurement_stamp_ns_) * 1e-9 <= params_.sensor_timeout_s) {
    odom_pub_->publish(getFilteredOdomMessage());
  }
}

nav_msgs::msg::Odometry FwUkfNode::getFilteredOdomMessage() {
  const auto& x = filter_.getState();
  const auto& P = filter_.getCovariance();
  nav_msgs::msg::Odometry odom;
  // This is the estimate's measurement epoch, not the wall/timer publish time.
  odom.header.stamp = rclcpp::Time(last_measurement_stamp_ns_);
  odom.header.frame_id = odom_frame_;
  odom.child_frame_id = base_link_frame_;
  odom.pose.pose.position.x = x(StateX);
  odom.pose.pose.position.y = x(StateY);
  odom.pose.pose.orientation.w = 1.0;
  odom.twist.twist.linear.x = x(StateVx);
  odom.twist.twist.linear.y = x(StateVy);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      odom.pose.covariance[6 * i + j] = P(i, j);
      odom.twist.covariance[6 * i + j] = P(i + 2, j + 2);
    }
  }
  for (int i : {14, 21, 28, 35}) {
    odom.pose.covariance[i] = odom.twist.covariance[i] = 1e6;
  }
  return odom;
}

void FwUkfNode::vioCallback(const nav_msgs::msg::Odometry::SharedPtr msg) {
  if (msg->header.frame_id != odom_frame_ || msg->child_frame_id != odom_frame_) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "VIO must carry map-axis pose and velocity");
    return;
  }
  const int size = params_.vio_fuse_position ? VIO_SIZE : 2;
  auto z = std::make_shared<Measurement>(size);
  z->type = params_.vio_fuse_position ? MeasurementTypeVio : MeasurementTypeVioVelocity;
  z->stamp_ns = rclcpp::Time(msg->header.stamp).nanoseconds();
  z->covariance.setZero();
  const auto& p = msg->pose.pose.position;
  const auto& v = msg->twist.twist.linear;
  if (params_.vio_fuse_position) z->measurement << p.x, p.y, v.x, v.y;
  else z->measurement << v.x, v.y;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      if (params_.vio_fuse_position) z->covariance(i, j) = msg->pose.covariance[6 * i + j];
      z->covariance(size - 2 + i, size - 2 + j) = msg->twist.covariance[6 * i + j];
    }
  }
  if (!z->measurement.allFinite() || !z->covariance.allFinite() ||
      (z->covariance - z->covariance.transpose()).norm() > 1e-6 ||
      Eigen::LLT<Eigen::MatrixXd>(z->covariance).info() != Eigen::Success) {
    diagnose("invalid_covariance_or_value", z->stamp_ns * 1e-9, z->type);
    return;
  }
  if (measurement_queue_.size() >= static_cast<size_t>(params_.max_queue_size)) {
    diagnose("queue_full", z->stamp_ns * 1e-9, z->type);
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Measurement queue full; dropping incoming VIO");
    return;
  }
  measurement_queue_.push(z);
}

void FwUkfNode::vpsCallback(const nav_msgs::msg::Odometry::SharedPtr msg) {
  if (msg->header.frame_id != odom_frame_) return;
  auto z = std::make_shared<Measurement>(VPS_SIZE);
  z->type = MeasurementTypeVps;
  z->stamp_ns = rclcpp::Time(msg->header.stamp).nanoseconds();
  z->measurement << msg->pose.pose.position.x, msg->pose.pose.position.y;
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) z->covariance(i, j) = msg->pose.covariance[6 * i + j];
  if (!z->measurement.allFinite() || !z->covariance.allFinite() ||
      (z->covariance - z->covariance.transpose()).norm() > 1e-6 ||
      Eigen::LLT<Eigen::MatrixXd>(z->covariance).info() != Eigen::Success) {
    diagnose("invalid_covariance_or_value", z->stamp_ns * 1e-9, z->type);
    return;
  }
  if (measurement_queue_.size() >= static_cast<size_t>(params_.max_queue_size)) {
    diagnose("queue_full", z->stamp_ns * 1e-9, z->type);
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Measurement queue full; dropping incoming VPS");
    return;
  }
  measurement_queue_.push(z);
}

void FwUkfNode::loadParams() {
  if (!has_parameter("frequency")) declare_parameter("frequency", 20.0);
  if (!has_parameter("measurement_delay_s")) declare_parameter("measurement_delay_s", 1.0);
  if (!has_parameter("sensor_timeout_s")) declare_parameter("sensor_timeout_s", 3.0);
  if (!has_parameter("max_queue_size")) declare_parameter("max_queue_size", 2000);
  if (!has_parameter("vio_fuse_position")) declare_parameter("vio_fuse_position", false);
  if (!has_parameter("vps_soft_frames")) declare_parameter("vps_soft_frames", 1);
  if (!has_parameter("vps_chi2_threshold")) declare_parameter("vps_chi2_threshold", 9.21);
  if (!has_parameter("base_link_frame")) declare_parameter("base_link_frame", "map");
  if (!has_parameter("odom_frame")) declare_parameter("odom_frame", "map");
  if (!has_parameter("initial_estimate_covariance")) declare_parameter("initial_estimate_covariance",
      std::vector<double>{4,0,0,0, 0,4,0,0, 0,0,1,0, 0,0,0,1});
  if (!has_parameter("process_noise_covariance")) declare_parameter("process_noise_covariance",
      std::vector<double>{0.01,0,0,0, 0,0.01,0,0, 0,0,0.1,0, 0,0,0,0.1});
  params_.frequency = get_parameter("frequency").as_double();
  params_.measurement_delay_s = get_parameter("measurement_delay_s").as_double();
  params_.sensor_timeout_s = get_parameter("sensor_timeout_s").as_double();
  params_.max_queue_size = get_parameter("max_queue_size").as_int();
  params_.vio_fuse_position = get_parameter("vio_fuse_position").as_bool();
  params_.vps_soft_frames = get_parameter("vps_soft_frames").as_int();
  params_.vps_chi2_threshold = get_parameter("vps_chi2_threshold").as_double();
  base_link_frame_ = get_parameter("base_link_frame").as_string();
  odom_frame_ = get_parameter("odom_frame").as_string();
  if (!std::isfinite(params_.frequency) || params_.frequency <= 0 || params_.frequency > 1000 ||
      !std::isfinite(params_.measurement_delay_s) || params_.measurement_delay_s < 0 ||
      !std::isfinite(params_.sensor_timeout_s) || params_.sensor_timeout_s <= params_.measurement_delay_s ||
      params_.max_queue_size <= 0 || params_.vps_soft_frames != 1 ||
      !std::isfinite(params_.vps_chi2_threshold) || params_.vps_chi2_threshold < 0 ||
      odom_frame_.empty() || base_link_frame_ != odom_frame_) {
    throw std::invalid_argument("Invalid horizontal UKF parameters; soft_frames must be 1, twist frame must equal map");
  }
  params_.initialCov = loadSquareMatrixFromParams(
      get_parameter("initial_estimate_covariance").as_double_array(), STATE_SIZE);
  params_.processNoiseCov = loadSquareMatrixFromParams(
      get_parameter("process_noise_covariance").as_double_array(), STATE_SIZE);
}

Eigen::MatrixXd FwUkfNode::loadSquareMatrixFromParams(const std::vector<double>& values, int dim) {
  if (values.size() != static_cast<size_t>(dim * dim))
    throw std::invalid_argument("UKF covariance must contain exactly 16 entries");
  Eigen::MatrixXd matrix(dim, dim);
  for (int i = 0; i < dim; ++i)
    for (int j = 0; j < dim; ++j) matrix(i, j) = values[i * dim + j];
  if (!matrix.allFinite() || (matrix - matrix.transpose()).norm() > 1e-9 ||
      Eigen::LLT<Eigen::MatrixXd>(matrix).info() != Eigen::Success)
    throw std::invalid_argument("UKF covariance must be finite, symmetric and positive definite");
  return matrix;
}

void FwUkfNode::clearMeasurementQueue() {
  while (!measurement_queue_.empty()) measurement_queue_.pop();
}

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::NodeOptions options;
    options.automatically_declare_parameters_from_overrides(true);
    rclcpp::spin(std::make_shared<FwUkfNode>(options));
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("fw_ukf_node"), "%s", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
