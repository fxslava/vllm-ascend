if(NOT VLLM_ASCEND_SOC_FAMILY MATCHES "^ascend950")
    message(FATAL_ERROR "TurboQuant native kernels require an Ascend 950 target")
endif()

set(TURBOQUANT_BINDINGS
    ${VLLM_ASCEND_TURBOQUANT_SOURCE_DIR}/bindings/torch_bindings.cpp
    ${VLLM_ASCEND_TURBOQUANT_SOURCE_DIR}/bindings/torch_ingress.cpp
    ${VLLM_ASCEND_TURBOQUANT_SOURCE_DIR}/bindings/torch_decode.cpp
    ${VLLM_ASCEND_TURBOQUANT_SOURCE_DIR}/common/turboquant_tiling.cpp)
foreach(source IN LISTS TURBOQUANT_BINDINGS)
    if(NOT EXISTS "${source}")
        message(FATAL_ERROR "Missing TurboQuant source: ${source}")
    endif()
endforeach()

if(NOT EXISTS ${ASCENDC_CMAKE_DIR}/asc-config.cmake)
    message(FATAL_ERROR
        "ASC language toolchain not found at ${ASCENDC_CMAKE_DIR}/asc-config.cmake. "
        "An ascend950 build of the TurboQuant kernel needs CANN 9.2 or newer.")
endif()
set(CMAKE_ASC_ARCHITECTURES "dav-3510" CACHE STRING "ASC --npu-arch target" FORCE)
include(${ASCENDC_CMAKE_DIR}/asc-config.cmake)
enable_language(ASC)
set(CMAKE_INCLUDE_SYSTEM_FLAG_ASC "-isystem ")
message(STATUS "ASC language toolchain enabled: --npu-arch=${CMAKE_ASC_ARCHITECTURES}")

ascendc_library(vllm_ascend_turboquant SHARED
    ${VLLM_ASCEND_TURBOQUANT_SOURCE_DIR}/ingress/native/turboquant_reshape_batch.cpp
    ${VLLM_ASCEND_TURBOQUANT_SOURCE_DIR}/ingress/native/turboquant_reshape_batch_wide.cpp
    ${VLLM_ASCEND_TURBOQUANT_SOURCE_DIR}/ingress/native/turboquant_reshape_scatter.cpp
    ${VLLM_ASCEND_TURBOQUANT_SOURCE_DIR}/decode/native/turboquant_fused_decode.cpp)
ascendc_compile_definitions(vllm_ascend_turboquant PRIVATE
    ASCEND_MICRO_CANN_LAUNCH ASCEND_TQ_FUSED_DECODE_GEMM_REDUCE=1 TURBOQUANT_INGRESS_NZ=1)
ascendc_compile_options(vllm_ascend_turboquant PRIVATE
    -Wall -Wextra -Werror
    -forward-options-to-host-compiler "SHELL:-Wall -Wextra -Werror"
    -DASCEND_MICRO_CANN_LAUNCH
    -DASCEND_TQ_FUSED_DECODE_GEMM_REDUCE=1
    -DTURBOQUANT_INGRESS_NZ=1)
# E8 has its own packet ABI and cache-basis query contract. Keep its exact
# floating-point flags independent of the native signed-nibble kernels.
ascendc_library(vllm_ascend_turboquant_e8 SHARED
    ${VLLM_ASCEND_TURBOQUANT_SOURCE_DIR}/bindings/asc_e8_reader.cpp
    ${VLLM_ASCEND_TURBOQUANT_SOURCE_DIR}/bindings/asc_e8_component.cpp
    ${VLLM_ASCEND_TURBOQUANT_SOURCE_DIR}/bindings/asc_e8_serving.cpp)
ascendc_compile_definitions(vllm_ascend_turboquant_e8 PRIVATE
    ASCEND_MICRO_CANN_LAUNCH ENABLE_CV_COMM_VIA_SSBUF=1)
ascendc_compile_options(vllm_ascend_turboquant_e8 PRIVATE
    -std=c++17 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
    -forward-options-to-host-compiler "SHELL:-Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
    -DASCEND_MICRO_CANN_LAUNCH
    -DENABLE_CV_COMM_VIA_SSBUF=1)
set(VLLM_ASCEND_TURBOQUANT_CANN_SYSTEM_DIRS
    "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include")
foreach(path IN ITEMS asc asc/include asc/include/basic_api asc/include/simt_api
        asc/impl/basic_api asc/impl/simt_api tikcpp/tikcfw tikcpp/tikcfw/interface tikcpp/tikcfw/impl)
    list(APPEND VLLM_ASCEND_TURBOQUANT_CANN_SYSTEM_DIRS
        "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/${path}" "${ASCEND_HOME_PATH}/${path}")
endforeach()
foreach(target IN ITEMS vllm_ascend_turboquant vllm_ascend_turboquant_e8)
    target_include_directories(${target} SYSTEM PRIVATE ${VLLM_ASCEND_TURBOQUANT_CANN_SYSTEM_DIRS})
endforeach()
