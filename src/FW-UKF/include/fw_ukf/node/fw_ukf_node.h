#pragma once

#include <eigen3/Eigen/Dense>
#include <memory>
#include <queue>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>

#include <fw_ukf/node/horizontal_filter.h>

using MeasurementQueue =
    std::priority_queue<MeasurementPtr, std::vector<MeasurementPtr>,
                        MeasurementTimeOrder>;

class FwUkfNode : public rclcpp::Node {
 public:
  explicit FwUkfNode(const rclcpp::NodeOptions& options);
  ~FwUkfNode() = default;
  void reset();

 protected:
  void update();
  void vioCallback(const nav_msgs::msg::Odometry::SharedPtr msg);
  void vpsCallback(const nav_msgs::msg::Odometry::SharedPtr msg);
  nav_msgs::msg::Odometry getFilteredOdomMessage();

  void loadParams();
  Eigen::MatrixXd loadSquareMatrixFromParams(const std::vector<double>& data,
                                             int dim);
  void clearMeasurementQueue();
  void diagnose(const char* result, double stamp, int type);

  rclcpp::Time last_expected;

  struct Params {
    double frequency;
    int vps_soft_frames;
    double vps_chi2_threshold;
    double measurement_delay_s;
    double sensor_timeout_s;
    int max_queue_size;
    bool vio_fuse_position;
    Eigen::MatrixXd initialCov;
    Eigen::MatrixXd processNoiseCov;

    Params()
        : initialCov(STATE_SIZE, STATE_SIZE),
          processNoiseCov(STATE_SIZE, STATE_SIZE) {}
  } params_;

  FwUkfFilter filter_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr diagnostics_pub_;
  rclcpp::TimerBase::SharedPtr update_timer_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr vio_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr vps_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr reset_sub_;

  std::string base_link_frame_;
  std::string odom_frame_;

  MeasurementQueue measurement_queue_;

  int64_t filter_origin_ns_{0};
  int64_t last_measurement_stamp_ns_{0};
  Eigen::Vector2d bootstrap_velocity_{Eigen::Vector2d::Zero()};
  int64_t bootstrap_velocity_stamp_ns_{-1};
};
