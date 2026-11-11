#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

struct Camera {
  cv::Mat K, D;
  cv::Size size;
};

static Camera readCamera(const std::string& filename) {
  cv::FileStorage fs(filename, cv::FileStorage::READ);
  if (!fs.isOpened() || std::string(fs["model_type"]) != "PINHOLE")
    throw std::runtime_error("Rectifier requires a readable PINHOLE calibration");
  Camera camera;
  camera.size = cv::Size(static_cast<int>(fs["image_width"]), static_cast<int>(fs["image_height"]));
  const auto p = fs["projection_parameters"];
  const auto d = fs["distortion_parameters"];
  camera.K = (cv::Mat_<double>(3, 3) << static_cast<double>(p["fx"]), 0., static_cast<double>(p["cx"]),
      0., static_cast<double>(p["fy"]), static_cast<double>(p["cy"]), 0., 0., 1.);
  camera.D = (cv::Mat_<double>(1, 4) << static_cast<double>(d["k1"]), static_cast<double>(d["k2"]),
      static_cast<double>(d["p1"]), static_cast<double>(d["p2"]));
  if (!cv::checkRange(camera.K) || !cv::checkRange(camera.D) ||
      camera.K.at<double>(0, 0) <= 0 || camera.K.at<double>(1, 1) <= 0 ||
      camera.size.width <= 0 || camera.size.height <= 0)
    throw std::runtime_error("Invalid rectifier camera calibration");
  return camera;
}

class RectifyLeft : public rclcpp::Node {
 public:
  RectifyLeft() : Node("fw_left_rectifier") {
    declare_parameter("input_topic", "/left/downsample_raw");
    declare_parameter("output_topic", "/fgi/left/image_undistorted");
    declare_parameter("raw_calibration", "");
    declare_parameter("output_calibration", "");
    declare_parameter("use_gpu", true);
    input_ = readCamera(get_parameter("raw_calibration").as_string());
    const auto output = readCamera(get_parameter("output_calibration").as_string());
    if (output.size != input_.size || cv::norm(output.D) > 1e-12)
      throw std::runtime_error("Output camera must have matching dimensions and zero distortion");
    // R=I: image axes do not rotate, so the existing camera/IMU extrinsic stays valid.
    cv::initUndistortRectifyMap(input_.K, input_.D, cv::Mat::eye(3, 3, CV_64F), output.K,
                               output.size, CV_32FC1, map_x_, map_y_);
    gpu_ = get_parameter("use_gpu").as_bool();
    if (gpu_) {
      if (cv::cuda::getCudaEnabledDeviceCount() < 1)
        throw std::runtime_error("OpenCV CUDA requested but no usable CUDA device exists; no silent CPU fallback");
      cv::cuda::setDevice(0);
      gpu_x_.upload(map_x_);
      gpu_y_.upload(map_y_);
    }
    pub_ = create_publisher<sensor_msgs::msg::Image>(get_parameter("output_topic").as_string(), 100);
    sub_ = create_subscription<sensor_msgs::msg::Image>(get_parameter("input_topic").as_string(),
        rclcpp::SensorDataQoS().keep_last(100),
        [this](sensor_msgs::msg::Image::ConstSharedPtr msg) { image(msg); });
    RCLCPP_INFO(get_logger(), "OpenCV %s, shared left undistortion using %s; original header preserved",
                CV_VERSION, gpu_ ? "CUDA remap" : "CPU remap");
  }

 private:
  void rectify(const cv::Mat& input, cv::Mat& output) {
    if (gpu_) {
      gpu_input_.upload(input);
      cv::cuda::remap(gpu_input_, gpu_output_, gpu_x_, gpu_y_, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
      gpu_output_.download(output);
    } else cv::remap(input, output, map_x_, map_y_, cv::INTER_LINEAR);
  }
  void image(sensor_msgs::msg::Image::ConstSharedPtr msg) {
    try {
      auto source = cv_bridge::toCvShare(msg, "mono8");
      if (source->image.size() != input_.size)
        throw std::runtime_error("Left image dimensions do not match calibration");
      cv::Mat output;
      rectify(source->image, output);
      pub_->publish(*cv_bridge::CvImage(msg->header, "mono8", output).toImageMsg());
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "Rectifier rejected image: %s", e.what());
    }
  }
  Camera input_;
  bool gpu_;
  cv::Mat map_x_, map_y_;
  cv::cuda::GpuMat gpu_x_, gpu_y_, gpu_input_, gpu_output_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  try {
    auto node = std::make_shared<RectifyLeft>();
    rclcpp::spin(node);
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("fw_left_rectifier"), "%s", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
