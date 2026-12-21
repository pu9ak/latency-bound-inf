# Frameglass ADR NVBit tool. Build (cmake >= 3.29; NVBit 1.8.2 unpacked at NVBIT_DIR):
#   cmake -S visualizer/adr -B <build> -DNVBIT_DIR=<nvbit_release_aarch64> \
#         -DNVBIT_TOOL_CUDA_ARCHITECTURES=110
#   cmake --build <build>          ->  <build>/adr.so
cmake_minimum_required(VERSION 3.29)
project(frameglass_adr LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
if(NOT NVBIT_DIR)
  message(FATAL_ERROR "set -DNVBIT_DIR=<path to nvbit_release_aarch64>")
endif()
include("${NVBIT_DIR}/tools/cmake/NVBitTool.cmake")
add_nvbit_tool(adr SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/adr.cu")
nvbit_add_tool_kernel(adr
  SOURCE "${NVBIT_DIR}/tools/mem_trace/tool_func/flush_channel.cu"
  MAIN_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/adr.cu"
  BIN2C_NAME flush_channel_bin
)
