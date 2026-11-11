cmake_minimum_required(VERSION 3.8)
project(fw_vps)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclpy REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs cudawarping)

# Optional on machines without CUDA. Explicit CUDA requests fail, not silently
# falling back. No additional Python package or OpenCV build is installed.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  add_library(fw_vps_hamming SHARED native/hamming.cu)
  set_target_properties(fw_vps_hamming PROPERTIES CUDA_ARCHITECTURES 87)
  install(TARGETS fw_vps_hamming LIBRARY DESTINATION lib)
endif()

# Private copied ORT deployment; do not source or link against the SuperVINS overlay.
set(FW_VPS_ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../ThirdParty/supervins_onnx/runtime" CACHE PATH "Copied ONNX Runtime CUDA")
if(EXISTS "${FW_VPS_ORT_ROOT}/include/onnxruntime/onnxruntime_cxx_api.h")
  add_library(fw_vps_onnx SHARED native/onnx_matcher.cpp)
  target_compile_features(fw_vps_onnx PRIVATE cxx_std_17)
  target_include_directories(fw_vps_onnx PRIVATE "${FW_VPS_ORT_ROOT}/include/onnxruntime")
  target_link_libraries(fw_vps_onnx "${FW_VPS_ORT_ROOT}/lib/libonnxruntime.so")
  set_target_properties(fw_vps_onnx PROPERTIES BUILD_RPATH "${FW_VPS_ORT_ROOT}/lib" INSTALL_RPATH "${FW_VPS_ORT_ROOT}/lib")
  install(TARGETS fw_vps_onnx LIBRARY DESTINATION lib)
endif()

ament_python_install_package(${PROJECT_NAME} PACKAGE_DIR src/${PROJECT_NAME})

install(PROGRAMS
  src/fw_vps/fw_vps_node.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  launch
  config
  maps
  DESTINATION share/${PROJECT_NAME}/
  PATTERN "__pycache__" EXCLUDE
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(classical_vps test/test_classical.py)
  ament_add_pytest_test(classical_geometry test/test_matching.py)
  ament_add_pytest_test(match_visualization test/test_visualization.py)
  ament_add_pytest_test(kernel_geometry test/test_kernel.py)
  ament_add_pytest_test(cuda_hamming test/test_acceleration.py)
  ament_add_pytest_test(trajectory_view test/test_trajectory_view.py)
  ament_add_pytest_test(onnx_matching test/test_onnx_matching.py)
  ament_add_pytest_test(shared_alignment test/test_alignment.py)
  ament_add_pytest_test(shared_alignment_node test/test_alignment_node.py)
  ament_add_pytest_test(backend_comparison_report test/test_comparison_report.py)
  ament_add_pytest_test(multisequence_study test/test_multisequence_study.py)
endif()

ament_package()
