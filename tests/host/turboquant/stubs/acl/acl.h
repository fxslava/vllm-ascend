#pragma once
#include <cstdint>
using aclrtStream = void*;
using aclError = int;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_DEVICE_INFO_VECTOR_CORE_NUM = 0;
enum aclrtDevAttr { ACL_DEV_ATTR_AICORE_CORE_NUM, ACL_DEV_ATTR_VECTOR_CORE_NUM };
enum aclrtDevResLimitType { ACL_RT_DEV_RES_CUBE_CORE, ACL_RT_DEV_RES_VECTOR_CORE };
int aclGetDeviceCapability(int, int, std::int64_t*);
aclError aclrtGetDeviceInfo(std::uint32_t, aclrtDevAttr, std::int64_t*);
aclError aclrtGetDeviceResLimit(std::int32_t, aclrtDevResLimitType, std::uint32_t*);
aclError aclrtGetResInCurrentThread(aclrtDevResLimitType, std::uint32_t*);
aclError aclrtGetStreamResLimit(aclrtStream, aclrtDevResLimitType, std::uint32_t*);
