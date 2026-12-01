#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include <acl/acl.h>
#include <acl/error_codes/rt_error_codes.h>

namespace ascend_micro::fused_decode {

inline std::uint32_t decode_capacity_limit(std::uint32_t available, aclError status,
                                           std::uint32_t limit, const char* operation)
{
    if (status == ACL_ERROR_RT_FEATURE_NOT_SUPPORT) return available;
    if (status != ACL_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    if (!limit) throw std::runtime_error(std::string(operation) + " returned zero cores");
    return std::min(available, limit);
}

inline std::pair<std::uint32_t, std::uint32_t> decode_physical_capacity(std::uint32_t device)
{
    static std::mutex guard;
    static std::map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> capacities;
    const std::lock_guard<std::mutex> held(guard);
    const auto found = capacities.find(device);
    if (found != capacities.end()) return found->second;
    std::int64_t cube_cores = 0;
    std::int64_t vector_cores = 0;
    const auto cube_status = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_AICORE_CORE_NUM, &cube_cores);
    const auto vector_status = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector_cores);
    if (cube_status != ACL_SUCCESS || vector_status != ACL_SUCCESS)
        throw std::runtime_error("decode physical core-count query failed");
    if (cube_cores <= 0 || cube_cores > UINT32_MAX || vector_cores < 2 || vector_cores > UINT32_MAX)
        throw std::runtime_error("decode physical core-count query returned invalid capacity");
    const std::pair<std::uint32_t, std::uint32_t> physical{
        static_cast<std::uint32_t>(cube_cores), static_cast<std::uint32_t>(vector_cores)};
    capacities.emplace(device, physical);
    return physical;
}

inline std::uint32_t decode_hardware_capacity(std::uint32_t device, void* stream)
{
    if (device > INT32_MAX) throw std::invalid_argument("decode device index exceeds int32");
    auto physical = decode_physical_capacity(device);
    auto cube_cores = physical.first;
    auto vector_cores = physical.second;
    std::uint32_t limit = 0;
    auto status = aclrtGetDeviceResLimit(static_cast<std::int32_t>(device), ACL_RT_DEV_RES_CUBE_CORE, &limit);
    cube_cores = decode_capacity_limit(cube_cores, status, limit, "aclrtGetDeviceResLimit(CUBE)");
    limit = 0;
    status = aclrtGetDeviceResLimit(static_cast<std::int32_t>(device), ACL_RT_DEV_RES_VECTOR_CORE, &limit);
    vector_cores = decode_capacity_limit(vector_cores, status, limit, "aclrtGetDeviceResLimit(VECTOR)");
    limit = 0;
    status = aclrtGetResInCurrentThread(ACL_RT_DEV_RES_CUBE_CORE, &limit);
    cube_cores = decode_capacity_limit(cube_cores, status, limit, "aclrtGetResInCurrentThread(CUBE)");
    limit = 0;
    status = aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &limit);
    vector_cores = decode_capacity_limit(vector_cores, status, limit, "aclrtGetResInCurrentThread(VECTOR)");
    limit = 0;
    status = aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_CUBE_CORE, &limit);
    cube_cores = decode_capacity_limit(cube_cores, status, limit, "aclrtGetStreamResLimit(CUBE)");
    limit = 0;
    status = aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &limit);
    vector_cores = decode_capacity_limit(vector_cores, status, limit, "aclrtGetStreamResLimit(VECTOR)");
    const auto available = std::min(cube_cores, vector_cores / 2);
    if (!available) throw std::runtime_error("decode has no complete MIX AIC/AIV resource group");
    return available;
}

}
