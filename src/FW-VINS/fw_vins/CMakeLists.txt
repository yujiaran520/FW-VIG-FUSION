cmake_minimum_required(VERSION 3.5)
project(fw_vins)

set(CMAKE_CXX_STANDARD 14)
add_compile_options(-Wextra -Wpedantic)

set(CMAKE_BUILD_TYPE Release)

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rcpputils REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(camera_models REQUIRED)
find_package(image_transport REQUIRED)


find_package(OpenCV REQUIRED)
find_package(Ceres REQUIRED)
find_package(yaml-cpp REQUIRED)

include_directories(${CERES_INCLUDE_DIRS})

# include camera_models
include_directories("../camera_models/include")

set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
find_package(Eigen3)
include_directories(
  ${EIGEN3_INCLUDE_DIR}
)

set(DRT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/drt_vio_init")
# Unmodified upstream includes Pangolin, but the selected core uses no GUI symbols.
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/drt_headless/pangolin")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/drt_headless/pangolin/pangolin.h" "#pragma once\n// Unused upstream GUI include only.\n")
add_library(drt_seed_core STATIC
    src/initial/drt_seed_bridge.cpp
    ${DRT_ROOT}/src/initMethod/drtVioInit.cpp
    ${DRT_ROOT}/src/initMethod/drtLooselyCoupled.cpp
    ${DRT_ROOT}/src/initMethod/drtTightlyCoupled.cpp
    ${DRT_ROOT}/src/initMethod/polynomial.cc
    ${DRT_ROOT}/src/IMU/imuPreintegrated.cpp)
set_target_properties(drt_seed_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(drt_seed_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/drt_headless"
    "${DRT_ROOT}/include" "${DRT_ROOT}/thirdparty/Sophus" ${OpenCV_INCLUDE_DIRS})
target_compile_definitions(drt_seed_core PRIVATE SOPHUS_USE_BASIC_LOGGING
    G=drt_original_gravity FOCAL_LENGTH=drt_original_focal_length MIN_PARALLAX=drt_original_min_parallax
    FeaturePerFrame=DrtOriginalFeaturePerFrame SFMFeature=DrtOriginalSFMFeature)
target_link_libraries(drt_seed_core PRIVATE Eigen3::Eigen ${CERES_LIBRARIES} ${OpenCV_LIBS})

add_library(fw_vins_lib
    src/estimator/parameters.cpp
    src/estimator/estimator.cpp
    src/estimator/flapping_estimator.cpp
    src/estimator/structureless_estimator.cpp
    src/estimator/initialization_diagnostics.cpp
    src/factor/flapping_model.cpp
    src/estimator/feature_manager.cpp
    src/factor/pose_local_parameterization.cpp
    src/factor/projectionTwoFrameOneCamFactor.cpp
    src/factor/projectionTwoFrameTwoCamFactor.cpp
    src/factor/projectionOneFrameTwoCamFactor.cpp
    src/factor/marginalization_factor.cpp
    src/utility/utility.cpp
    src/utility/visualization.cpp
    src/utility/CameraPoseVisualization.cpp
    src/initial/solve_5pts.cpp
    src/initial/initial_aligment.cpp
    src/initial/initial_sfm.cpp
    src/initial/initial_ex_rotation.cpp
    src/initial/structureless_options.cpp
    src/initial/structureless_initialization.cpp
    src/initial/static_initializer.cpp
    src/initial/drt_seed.cpp
    src/initial/structureless_condition.cpp
    src/initial/thirdparty_viba.cpp
    src/featureTracker/feature_tracker.cpp)
target_link_libraries(fw_vins_lib drt_seed_core ${OpenCV_LIBS} ${CERES_LIBRARIES} yaml-cpp)

ament_target_dependencies(fw_vins_lib rclcpp rcpputils std_msgs visualization_msgs geometry_msgs nav_msgs tf2 tf2_ros cv_bridge camera_models image_transport)

add_executable(fw_vins_node src/fw_vins_node.cpp)
ament_target_dependencies(fw_vins_node rclcpp rcpputils std_msgs visualization_msgs geometry_msgs nav_msgs tf2 tf2_ros cv_bridge camera_models image_transport)
target_link_libraries(fw_vins_node fw_vins_lib) 

# Install launch files
install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

install(
  DIRECTORY ../config/
  DESTINATION share/${PROJECT_NAME}/config
)

# Ship the selected dependency sources, attribution and licenses with the node.
install(DIRECTORY third_party/drt_vio_init/ DESTINATION share/${PROJECT_NAME}/third_party/drt_vio_init)
install(DIRECTORY third_party/structureless_vi_ba/ DESTINATION share/${PROJECT_NAME}/third_party/structureless_vi_ba)
install(DIRECTORY docs/ DESTINATION share/${PROJECT_NAME}/docs)

# Install nodes
install(
  TARGETS fw_vins_node
  DESTINATION lib/${PROJECT_NAME}
)



if(BUILD_TESTING)
    enable_testing()
    add_executable(test_static_initialization tests/test_static_initialization.cpp)
    target_compile_options(test_static_initialization PRIVATE -O1)
    target_link_libraries(test_static_initialization fw_vins_lib)
    ament_target_dependencies(test_static_initialization rclcpp rcpputils)
    add_test(NAME static_initialization COMMAND test_static_initialization)

    add_executable(test_multiframe_svd tests/test_multiframe_svd.cpp)
    target_link_libraries(test_multiframe_svd fw_vins_lib)
    ament_target_dependencies(test_multiframe_svd rclcpp rcpputils)
    add_test(NAME multiframe_svd COMMAND test_multiframe_svd)

    add_executable(test_flapping_imu_loss tests/test_flapping_imu_loss.cpp)
    target_compile_options(test_flapping_imu_loss PRIVATE -O1)
    target_link_libraries(test_flapping_imu_loss fw_vins_lib)
    ament_target_dependencies(test_flapping_imu_loss rclcpp rcpputils)
    add_test(NAME flapping_imu_loss COMMAND test_flapping_imu_loss)
endif()

# Older checkouts may also carry the standalone reference-factor test suite.
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_flapping.cpp")
    add_executable(test_flapping tests/test_flapping.cpp)
    target_compile_options(test_flapping PRIVATE -O1)
    target_link_libraries(test_flapping fw_vins_lib)
    ament_target_dependencies(test_flapping rclcpp rcpputils)
    add_test(NAME flapping_preintegration COMMAND test_flapping)
endif()
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_structureless.cpp")
    # Test only: evaluate the verbatim upstream residuals without using their
    # inconsistent analytical Jacobians or manifold in the production solver.
    set(BA_REFERENCE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/structureless_vi_ba/upstream")
    add_library(thirdparty_factor_reference STATIC
        tests/thirdparty_reference_bridge.cpp
        ${BA_REFERENCE}/src/factor/epipolar_contraint_factor.cpp
        ${BA_REFERENCE}/src/factor/imuIntegFactor.cc)
    target_include_directories(thirdparty_factor_reference PRIVATE
        "${BA_REFERENCE}/include" "${DRT_ROOT}/include" "${DRT_ROOT}/thirdparty/Sophus"
        "${CMAKE_CURRENT_BINARY_DIR}/drt_headless" ${OpenCV_INCLUDE_DIRS})
    target_compile_definitions(thirdparty_factor_reference PRIVATE SOPHUS_USE_BASIC_LOGGING Utility=ThirdpartyReferenceUtility)
    target_link_libraries(thirdparty_factor_reference Eigen3::Eigen ${CERES_LIBRARIES})
    add_executable(test_structureless tests/test_structureless.cpp)
    # Template-heavy validation driver: keep rebuilds lightweight. Production
    # fw_vins_lib / fw_vins_node remain Release; these tests are not timing benchmarks.
    target_compile_options(test_structureless PRIVATE -O1)
    target_link_libraries(test_structureless fw_vins_lib thirdparty_factor_reference drt_seed_core)
    ament_target_dependencies(test_structureless rclcpp rcpputils)
    add_test(NAME structureless_initialization COMMAND test_structureless ${CMAKE_CURRENT_SOURCE_DIR}/../config/FWAF-VID)
endif()

ament_package()
