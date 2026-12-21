#if defined(ASCEND_MICRO_CANN_LAUNCH) && !defined(__CCE_AICORE__)
#include "kernel_operator.h"
#include "../common/e8_serving.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
extern "C" __global__ __aicore__ void e8_prepare_serving(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t) {}
extern "C" __global__ __aicore__ void e8_gather_serving(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, std::uint32_t, std::uint32_t, std::uint32_t, std::uint64_t) {}
extern "C" __global__ __aicore__ void e8_scatter_packets(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t) {}
#pragma clang diagnostic pop
#endif
#include "../decode/e8/e8_serving.cpp"
