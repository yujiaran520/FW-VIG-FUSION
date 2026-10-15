cmake_minimum_required(VERSION 3.18)
project(loop_fusion)

set(CMAKE_CXX_STANDARD 14)
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wextra> $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>)
set(CMAKE_BUILD_TYPE Release)

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(camera_models REQUIRED)

find_package(OpenCV)
find_package(Ceres REQUIRED)
set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
find_package(Eigen3)

option(LOOP_ENABLE_CUDA "Build vocabulary-compatible CUDA BRIEF/Hamming kernels" ON)
include(CheckLanguage)
if(LOOP_ENABLE_CUDA)
    check_language(CUDA)
endif()
set(LOOP_GPU_SOURCE src/loop_gpu_stub.cpp)
if(LOOP_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 14)
    set(LOOP_GPU_SOURCE src/loop_gpu.cu)
endif()

include_directories( ${CERES_INCLUDE_DIRS}  ${EIGEN3_INCLUDE_DIR}) #${catkin_INCLUDE_DIRS})



add_executable(loop_fusion_node
    src/pose_graph_node.cpp
    src/pose_graph.cpp
    src/keyframe.cpp
    src/loop_options.cpp
    ${LOOP_GPU_SOURCE}
    src/utility/CameraPoseVisualization.cpp
    src/ThirdParty/DBoW/BowVector.cpp
    src/ThirdParty/DBoW/FBrief.cpp
    src/ThirdParty/DBoW/FeatureVector.cpp
    src/ThirdParty/DBoW/QueryResults.cpp
    src/ThirdParty/DBoW/ScoringObject.cpp
    src/ThirdParty/DUtils/Random.cpp
    src/ThirdParty/DUtils/Timestamp.cpp
    src/ThirdParty/DVision/BRIEF.cpp
    src/ThirdParty/VocabularyBinary.cpp
    )

    
# added from DEBUG
ament_target_dependencies(loop_fusion_node camera_models rclcpp ament_index_cpp std_msgs sensor_msgs visualization_msgs nav_msgs cv_bridge OpenCV) # roslib) # does 'roslib' really need ??

target_link_libraries(loop_fusion_node ${OpenCV_LIBS} ${CERES_LIBRARIES} curl ) #${catkin_LIBRARIES}  )



# Install nodes
install(
  TARGETS loop_fusion_node
  DESTINATION lib/${PROJECT_NAME}
)

# Package-local assets work for both merged and isolated colcon installations.
install(FILES ../support_files/brief_pattern.yml
        DESTINATION share/${PROJECT_NAME}/../support_files)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../support_files/brief_k10L6.bin")
    install(FILES ../support_files/brief_k10L6.bin
            DESTINATION share/${PROJECT_NAME}/../support_files)
else()
    message(STATUS "Loop vocabulary not bundled; download support_files/brief_k10L6.bin before enabling loop closure")
endif()

if(BUILD_TESTING)
    enable_testing()
    add_executable(test_loop_options tests/test_loop_options.cpp src/loop_options.cpp)
    target_link_libraries(test_loop_options ${OpenCV_LIBS})
    add_test(NAME loop_options COMMAND test_loop_options ${CMAKE_CURRENT_SOURCE_DIR}/../config/FWAF-VID)
    add_executable(test_loop_gpu tests/test_loop_gpu.cpp ${LOOP_GPU_SOURCE} src/ThirdParty/DVision/BRIEF.cpp
                   src/ThirdParty/DUtils/Random.cpp src/ThirdParty/DUtils/Timestamp.cpp)
    target_link_libraries(test_loop_gpu ${OpenCV_LIBS})
    add_test(NAME loop_gpu_equivalence COMMAND test_loop_gpu ${CMAKE_CURRENT_SOURCE_DIR}/../support_files/brief_pattern.yml)
    set_tests_properties(loop_gpu_equivalence PROPERTIES SKIP_RETURN_CODE 77)
endif()



#install(TARGETS
#    loop_fusion_node
#    DESTINATION lib/${PROJECT_NAME}
#)


#install(TARGETS loop_fusion_node
#    ARCHIVE DESTINATION lib
#    LIBRARY DESTINATION lib
#    RUNTIME DESTINATION bin
#)

#install(TARGETS loop_fusion_node
#    RUNTIME DESTINATION lib/${PROJECT_NAME}
#)





ament_package()
