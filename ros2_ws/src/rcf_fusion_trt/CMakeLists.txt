cmake_minimum_required(VERSION 3.17)
project(rcf_fusion_trt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake QUIET)

# TensorRT + CUDA are only in the dev image (not in the CPU-only CI image): without them the package
# configures to nothing, so `colcon build` stays green in CI.
if(NOT DEFINED CUDAToolkit_ROOT AND EXISTS /usr/local/cuda)
  set(CUDAToolkit_ROOT /usr/local/cuda)   # nvcc is not on PATH in the dev image
endif()
find_package(CUDAToolkit QUIET)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h PATHS /usr/include/x86_64-linux-gnu /usr/include)
find_library(NVINFER_LIB nvinfer PATHS /usr/lib/x86_64-linux-gnu)
find_library(NVINFER_PLUGIN_LIB nvinfer_plugin PATHS /usr/lib/x86_64-linux-gnu)

if(NOT CUDAToolkit_FOUND OR NOT TENSORRT_INCLUDE_DIR OR NOT NVINFER_LIB OR NOT NVINFER_PLUGIN_LIB)
  message(WARNING "rcf_fusion_trt: CUDA/TensorRT not found - skipping (expected in CPU-only CI). "
    "CUDAToolkit_FOUND=${CUDAToolkit_FOUND} TENSORRT_INCLUDE_DIR=${TENSORRT_INCLUDE_DIR} "
    "NVINFER_LIB=${NVINFER_LIB} NVINFER_PLUGIN_LIB=${NVINFER_PLUGIN_LIB}")
  if(ament_cmake_FOUND)
    ament_package()
  endif()
  return()
endif()
message(STATUS "rcf_fusion_trt: TensorRT ${TENSORRT_INCLUDE_DIR}, ${NVINFER_LIB}")

# Core runtime: plain C++17 + TensorRT + CUDA runtime, no ROS dependency
add_library(rcf_fusion_trt_core src/trt_engine.cpp)
target_include_directories(rcf_fusion_trt_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_include_directories(rcf_fusion_trt_core SYSTEM PRIVATE ${TENSORRT_INCLUDE_DIR})
target_link_libraries(rcf_fusion_trt_core PUBLIC CUDA::cudart PRIVATE ${NVINFER_LIB} ${NVINFER_PLUGIN_LIB})
target_compile_options(rcf_fusion_trt_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Werror)
set_target_properties(rcf_fusion_trt_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(trt_parity src/trt_parity.cpp)
target_link_libraries(trt_parity rcf_fusion_trt_core)
target_compile_options(trt_parity PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Werror)

if(ament_cmake_FOUND)
  install(TARGETS trt_parity DESTINATION lib/${PROJECT_NAME})
  install(DIRECTORY include/ DESTINATION include)
  install(TARGETS rcf_fusion_trt_core ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
  ament_package()
endif()
