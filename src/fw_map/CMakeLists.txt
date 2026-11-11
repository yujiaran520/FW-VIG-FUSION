cmake_minimum_required(VERSION 3.8)
project(fw_map)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# Install Python modules (sources live under src/<pkg>/ per colcon layout)
ament_python_install_package(${PROJECT_NAME} PACKAGE_DIR src/${PROJECT_NAME})


if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(georeference test/test_projected_map.py)
  ament_add_pytest_test(map_provider test/test_map_provider.py)
endif()

ament_package()
