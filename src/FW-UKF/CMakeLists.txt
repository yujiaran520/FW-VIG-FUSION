cmake_minimum_required(VERSION 3.5)
project(fw_ukf)

# Default to C++14
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 14)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(Eigen3 REQUIRED)

include_directories(include)

add_executable(fw_ukf_node
    src/horizontal_filter.cpp
    src/fw_ukf_node.cpp
)

ament_target_dependencies(fw_ukf_node
  nav_msgs 
  rclcpp
  std_msgs
)
target_link_libraries(fw_ukf_node Eigen3::Eigen)

install(TARGETS fw_ukf_node
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch params
  DESTINATION share/${PROJECT_NAME}
  PATTERN "*~" 
  EXCLUDE
  PATTERN "__pycache__" EXCLUDE
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(horizontal_fusion_test test/horizontal_tests.cpp test/localization_tests.cpp src/horizontal_filter.cpp)
  target_link_libraries(horizontal_fusion_test Eigen3::Eigen)
  ament_add_gtest(ukf_math_test test/ukf_helpers_tests.cpp test/ukf_tests.cpp)
  target_link_libraries(ukf_math_test Eigen3::Eigen)
endif()

ament_package()
