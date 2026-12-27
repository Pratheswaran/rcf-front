cmake_minimum_required(VERSION 3.16)
project(rcf_ego_motion LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Core algorithms: plain C++17 + Eigen, no ROS dependency (portable, unit-testable)
add_library(rcf_ego_motion_core src/radar_ego.cpp)
target_include_directories(rcf_ego_motion_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(rcf_ego_motion_core PUBLIC Eigen3::Eigen)
target_compile_options(rcf_ego_motion_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Werror)
set_target_properties(rcf_ego_motion_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

find_package(ament_cmake QUIET)
if(ament_cmake_FOUND)
  install(DIRECTORY include/ DESTINATION include)
  install(TARGETS rcf_ego_motion_core EXPORT export_rcf_ego_motion
          ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
  if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(test_radar_ego test/test_radar_ego.cpp)
    target_link_libraries(test_radar_ego rcf_ego_motion_core)
    target_compile_definitions(test_radar_ego PRIVATE GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  endif()
  ament_export_targets(export_rcf_ego_motion HAS_LIBRARY_TARGET)
  ament_export_dependencies(Eigen3)
  ament_package()
else()
  # Plain CMake build (no ROS): cmake -S . -B build && cmake --build build && ctest --test-dir build
  enable_testing()
  find_package(GTest REQUIRED)
  add_executable(test_radar_ego test/test_radar_ego.cpp)
  target_link_libraries(test_radar_ego rcf_ego_motion_core GTest::gtest_main)
  target_compile_definitions(test_radar_ego PRIVATE GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  include(GoogleTest)
  gtest_discover_tests(test_radar_ego)
endif()
