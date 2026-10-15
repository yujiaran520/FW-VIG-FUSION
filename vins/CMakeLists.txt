cmake_minimum_required(VERSION 3.5)
project(vins)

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

add_library(vins_lib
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
    src/initial/drt_seed.cpp
    src/initial/structureless_condition.cpp
    src/initial/thirdparty_viba.cpp
    src/featureTracker/feature_tracker.cpp)
target_link_libraries(vins_lib drt_seed_core ${OpenCV_LIBS} ${CERES_LIBRARIES} yaml-cpp curl)

ament_target_dependencies(vins_lib rclcpp rcpputils std_msgs visualization_msgs geometry_msgs nav_msgs tf2 tf2_ros cv_bridge camera_models image_transport)

add_executable(vins_node src/rosNodeTest.cpp)
ament_target_dependencies(vins_node rclcpp rcpputils std_msgs visualization_msgs geometry_msgs nav_msgs tf2 tf2_ros cv_bridge camera_models image_transport)
target_link_libraries(vins_node vins_lib) 

add_executable(kitti_odom_test src/KITTIOdomTest.cpp)
ament_target_dependencies(kitti_odom_test rclcpp rcpputils std_msgs visualization_msgs geometry_msgs nav_msgs tf2 tf2_ros cv_bridge camera_models image_transport)
target_link_libraries(kitti_odom_test vins_lib) 

add_executable(kitti_gps_test src/KITTIGPSTest.cpp)
ament_target_dependencies(kitti_gps_test rclcpp rcpputils std_msgs visualization_msgs geometry_msgs nav_msgs tf2 tf2_ros cv_bridge camera_models image_transport)
target_link_libraries(kitti_gps_test vins_lib) 

# added from DEBUG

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
  TARGETS vins_node
  DESTINATION lib/${PROJECT_NAME}
)



# Install binaries
#install(TARGETS vins_node kitti_odom_test kitti_gps_test vins_lib
#    ARCHIVE DESTINATION lib
#    LIBRARY DESTINATION lib
#    RUNTIME DESTINATION bin
#)

# Install launch files
#install(DIRECTORY
#    launch
#    # config
#    # rviz
#    DESTINATION share/${PROJECT_NAME}
#    )


if(BUILD_TESTING)
    enable_testing()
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
    # vins_lib / vins_node remain Release; these tests are not timing benchmarks.
    target_compile_options(test_structureless PRIVATE -O1)
    target_link_libraries(test_structureless vins_lib thirdparty_factor_reference drt_seed_core)
    ament_target_dependencies(test_structureless rclcpp rcpputils)
    add_test(NAME structureless_initialization COMMAND test_structureless ${CMAKE_CURRENT_SOURCE_DIR}/../config/FWAF-VID)
    add_executable(replay_initialization tests/replay_initialization.cpp)
    target_link_libraries(replay_initialization vins_lib)
    ament_target_dependencies(replay_initialization rclcpp rcpputils)
    install(TARGETS replay_initialization DESTINATION lib/${PROJECT_NAME})
endif()

ament_package()
