cmake_minimum_required(VERSION 3.17)
project(rcf_fusion_trt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(RCF_WARNINGS -Wall -Wextra -Wpedantic -Wconversion -Werror)

find_package(ament_cmake QUIET)

# Decoder + image preprocessing: plain C++17, no TensorRT/CUDA -> built and tested everywhere (CI included)
add_library(rcf_fusion_decode src/decode.cpp src/image_preproc.cpp)
target_include_directories(rcf_fusion_decode PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_options(rcf_fusion_decode PRIVATE ${RCF_WARNINGS})
set_target_properties(rcf_fusion_decode PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(ament_cmake_FOUND)
  install(DIRECTORY include/ DESTINATION include)
  install(TARGETS rcf_fusion_decode ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
  if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(test_decode test/test_decode.cpp)
    target_link_libraries(test_decode rcf_fusion_decode)
    target_compile_definitions(test_decode PRIVATE GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
    ament_add_gtest(test_image_preproc test/test_image_preproc.cpp)
    target_link_libraries(test_image_preproc rcf_fusion_decode)
    target_compile_definitions(test_image_preproc PRIVATE GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  endif()
else()
  enable_testing()
  find_package(GTest REQUIRED)
  add_executable(test_decode test/test_decode.cpp)
  target_link_libraries(test_decode rcf_fusion_decode GTest::gtest_main)
  target_compile_definitions(test_decode PRIVATE GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_executable(test_image_preproc test/test_image_preproc.cpp)
  target_link_libraries(test_image_preproc rcf_fusion_decode GTest::gtest_main)
  target_compile_definitions(test_image_preproc PRIVATE GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  include(GoogleTest)
  gtest_discover_tests(test_decode)
  gtest_discover_tests(test_image_preproc)
endif()

# TensorRT runtime: only where CUDA + TensorRT are installed (dev image), skipped in CPU-only CI.
if(NOT DEFINED CUDAToolkit_ROOT AND EXISTS /usr/local/cuda)
  set(CUDAToolkit_ROOT /usr/local/cuda)   # nvcc is not on PATH in the dev image
endif()
find_package(CUDAToolkit QUIET)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h PATHS /usr/include/x86_64-linux-gnu /usr/include)
find_path(TENSORRT_PLUGIN_INCLUDE_DIR NvInferPlugin.h PATHS /usr/include/x86_64-linux-gnu /usr/include)
find_library(NVINFER_LIB nvinfer PATHS /usr/lib/x86_64-linux-gnu)
find_library(NVINFER_PLUGIN_LIB nvinfer_plugin PATHS /usr/lib/x86_64-linux-gnu)

if(CUDAToolkit_FOUND AND TENSORRT_INCLUDE_DIR AND TENSORRT_PLUGIN_INCLUDE_DIR AND NVINFER_LIB AND NVINFER_PLUGIN_LIB)
  message(STATUS "rcf_fusion_trt: TensorRT ${TENSORRT_INCLUDE_DIR}, ${NVINFER_LIB}")
  add_library(rcf_fusion_trt_core src/trt_engine.cpp)
  target_include_directories(rcf_fusion_trt_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
  target_include_directories(rcf_fusion_trt_core SYSTEM PRIVATE ${TENSORRT_INCLUDE_DIR} ${TENSORRT_PLUGIN_INCLUDE_DIR})
  target_link_libraries(rcf_fusion_trt_core PUBLIC CUDA::cudart PRIVATE ${NVINFER_LIB} ${NVINFER_PLUGIN_LIB})
  target_compile_options(rcf_fusion_trt_core PRIVATE ${RCF_WARNINGS})
  set_target_properties(rcf_fusion_trt_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

  add_executable(trt_parity src/trt_parity.cpp)
  target_link_libraries(trt_parity rcf_fusion_trt_core rcf_fusion_decode)
  target_compile_options(trt_parity PRIVATE ${RCF_WARNINGS})
  if(ament_cmake_FOUND)
    install(TARGETS trt_parity DESTINATION lib/${PROJECT_NAME})
    install(TARGETS rcf_fusion_trt_core ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
  endif()
else()
  message(WARNING "rcf_fusion_trt: CUDA/TensorRT not found - building the decoder only (expected in CPU-only CI). "
    "CUDAToolkit_FOUND=${CUDAToolkit_FOUND} NvInfer.h=${TENSORRT_INCLUDE_DIR} NvInferPlugin.h=${TENSORRT_PLUGIN_INCLUDE_DIR} "
    "nvinfer=${NVINFER_LIB} nvinfer_plugin=${NVINFER_PLUGIN_LIB}")
endif()

if(ament_cmake_FOUND)
  ament_package()
endif()
