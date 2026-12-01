#include "csrc/attention/turboquant/common/turboquant_capacity.h"

#include <cassert>

namespace {
struct CapacityFixture {
    std::uint32_t device_cube = 36, device_vector = 72;
    std::uint32_t thread_cube = 32, thread_vector = 64;
    std::uint32_t stream_cube = 28, stream_vector = 56;
    std::uint32_t default_cube = 14, default_vector = 28;
    aclError device_status = ACL_SUCCESS, thread_status = ACL_SUCCESS, stream_status = ACL_SUCCESS;
    unsigned physical_queries = 0;
};

CapacityFixture& fixture()
{
    static CapacityFixture value;
    return value;
}

template<class Function>
void require_failure(Function operation)
{
    bool failed = false;
    try { operation(); }
    catch (const std::runtime_error&) { failed = true; }
    assert(failed);
}
}

aclError aclrtGetDeviceInfo(std::uint32_t, aclrtDevAttr type, std::int64_t* value)
{
    ++fixture().physical_queries;
    *value = type == ACL_DEV_ATTR_AICORE_CORE_NUM ? 36 : 72;
    return ACL_SUCCESS;
}

aclError aclrtGetDeviceResLimit(std::int32_t, aclrtDevResLimitType type, std::uint32_t* value)
{
    *value = type == ACL_RT_DEV_RES_CUBE_CORE ? fixture().device_cube : fixture().device_vector;
    return fixture().device_status;
}

aclError aclrtGetResInCurrentThread(aclrtDevResLimitType type, std::uint32_t* value)
{
    *value = type == ACL_RT_DEV_RES_CUBE_CORE ? fixture().thread_cube : fixture().thread_vector;
    return fixture().thread_status;
}

aclError aclrtGetStreamResLimit(aclrtStream stream, aclrtDevResLimitType type, std::uint32_t* value)
{
    if (stream)
        *value = type == ACL_RT_DEV_RES_CUBE_CORE ? fixture().stream_cube : fixture().stream_vector;
    else
        *value = type == ACL_RT_DEV_RES_CUBE_CORE ? fixture().default_cube : fixture().default_vector;
    return fixture().stream_status;
}

int main()
{
    using ascend_micro::fused_decode::decode_hardware_capacity;
    auto* stream = reinterpret_cast<void*>(1);
    assert(decode_hardware_capacity(0, stream) == 28);
    assert(fixture().physical_queries == 2);
    fixture().stream_cube = 24;
    assert(decode_hardware_capacity(0, stream) == 24);
    assert(fixture().physical_queries == 2);
    assert(decode_hardware_capacity(0, nullptr) == 14);
    fixture().stream_cube = 28;
    fixture().stream_vector = 55;
    assert(decode_hardware_capacity(0, stream) == 27);
    fixture().stream_vector = 56;
    fixture().device_cube = 20;
    assert(decode_hardware_capacity(0, stream) == 20);
    fixture().device_cube = 36;
    fixture().thread_cube = 18;
    assert(decode_hardware_capacity(0, stream) == 18);
    fixture().thread_cube = 32;
    fixture().device_cube = 0;
    require_failure([&] { decode_hardware_capacity(0, stream); });
    fixture().device_cube = 36;
    fixture().thread_vector = 0;
    require_failure([&] { decode_hardware_capacity(0, stream); });
    fixture().thread_vector = 64;
    fixture().default_cube = 0;
    require_failure([&] { decode_hardware_capacity(0, nullptr); });
    fixture().default_cube = 14;
    fixture().device_status = 100000;
    require_failure([&] { decode_hardware_capacity(0, stream); });
    fixture().device_status = ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    fixture().thread_status = ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    fixture().stream_status = ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    assert(decode_hardware_capacity(0, stream) == 36);
    fixture().device_status = fixture().thread_status = fixture().stream_status = ACL_SUCCESS;
    assert(decode_hardware_capacity(1, stream) == 28);
    assert(fixture().physical_queries == 4);
    bool invalid_device = false;
    try { decode_hardware_capacity(UINT32_MAX, stream); }
    catch (const std::invalid_argument&) { invalid_device = true; }
    assert(invalid_device);
}
