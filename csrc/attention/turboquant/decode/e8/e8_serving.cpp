#include "../../common/e8_serving.hpp"

#if defined(__CCE_AICORE__)
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"

namespace e8_serving {

constexpr std::uint32_t kThreads = 256;

template <class T>
__simt_callee__ inline __attribute__((always_inline)) T ReadGlobal(__gm__ const T* address) {
    return asc_ldcg(const_cast<__gm__ T*>(address));
}

__aicore__ inline void InvalidateInputs(GM_ADDR address) {
    AscendC::GlobalTensor<std::uint8_t> anchor;
    anchor.SetGlobalBuffer(reinterpret_cast<__gm__ std::uint8_t*>(address));
    AscendC::DataCacheCleanAndInvalid<std::uint8_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
        AscendC::DcciDst::CACHELINE_OUT>(anchor);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

__simt_vf__ __launch_bounds__(256) inline void Prepare(
    __gm__ const float* query, __gm__ const std::int32_t* table,
    __gm__ const std::int32_t* lengths, __gm__ std::uint8_t* scratch,
    std::uint32_t tokens, std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t block_size,
    std::uint32_t num_blocks, std::uint32_t max_blocks, std::uint32_t splits,
    std::uint64_t offset_stride, std::uint64_t groups, std::uint64_t offset_bytes,
    std::uint64_t query_bytes, std::uint32_t block, std::uint32_t grid) {
    const DecodeLaunch launch{tokens, heads, kv_heads, block_size, num_blocks, max_blocks, splits, 1, 1.0f};
    const ScratchLayout layout{0, offset_bytes, query_bytes, 0, 0, 0,
        std::uint64_t{tokens} * kv_heads, groups, 0, offset_stride};
    const std::uint64_t thread = std::uint64_t{block} * kThreads + threadIdx.x;
    const std::uint64_t stride = std::uint64_t{grid} * kThreads;
    const std::uint32_t group_heads = launch.heads / launch.kv_heads;
    auto* tasks = reinterpret_cast<__gm__ e8_decode::Task*>(scratch);
    auto* offsets = reinterpret_cast<__gm__ std::uint64_t*>(scratch + layout.offsets);
    auto* padded = reinterpret_cast<__gm__ float*>(scratch + layout.query);
    const auto task_count = layout.lanes * launch.splits;
    for (auto index = thread; index < task_count * layout.offset_stride; index += stride) {
        const auto task_index = index / layout.offset_stride;
        const auto tile = index % layout.offset_stride;
        const auto lane = task_index / launch.splits;
        const auto token = lane / launch.kv_heads;
        const auto kv_head = lane % launch.kv_heads;
        const auto split = task_index % launch.splits;
        const auto raw_length = ReadGlobal(lengths + token);
        const auto length = raw_length > 0 && std::uint64_t(raw_length) <=
            std::uint64_t{launch.max_blocks} * launch.block_size ? std::uint32_t(raw_length) : 0u;
        const auto pages = (length + launch.block_size - 1) / launch.block_size;
        const auto width = (pages + launch.splits - 1) / launch.splits;
        const auto first_page = split * width;
        const auto end_page = first_page + width < pages ? first_page + width : pages;
        const auto first_row = first_page * launch.block_size;
        const auto end_row = end_page * launch.block_size < length ? end_page * launch.block_size : length;
        const auto rows = first_row < end_row ? end_row - first_row : 0;
        const auto tiles = (rows + e8_decode::kRows - 1) / e8_decode::kRows;
        std::uint64_t packet_offset = 0;
        if (tile < tiles) {
            const auto tiles_per_page = launch.block_size / e8_decode::kRows;
            const auto logical_tile = first_page * tiles_per_page + tile;
            const auto physical_page = ReadGlobal(table + token * launch.max_blocks + logical_tile / tiles_per_page);
            if (physical_page >= 0 && std::uint32_t(physical_page) < launch.num_blocks)
                packet_offset = ((std::uint64_t(physical_page) * tiles_per_page +
                    logical_tile % tiles_per_page) * launch.kv_heads + kv_head) * e8_decode::kPacketBytes;
        }
        asc_stcg(offsets + index, packet_offset);
        if (tile == 0) {
            bool valid_pages = true;
            for (auto page = first_page; page < end_page; ++page) {
                const auto physical_page = ReadGlobal(table + token * launch.max_blocks + page);
                valid_pages = valid_pages && physical_page >= 0 && std::uint32_t(physical_page) < launch.num_blocks;
            }
            asc_stcg(&tasks[task_index].offsets_index, task_index * layout.offset_stride);
            asc_stcg(&tasks[task_index].witness_tile, std::uint64_t{0});
            asc_stcg(&tasks[task_index].score_tile, std::uint64_t{0});
            asc_stcg(&tasks[task_index].tiles, valid_pages ? std::uint64_t{tiles} : std::uint64_t{0});
            asc_stcg(&tasks[task_index].last_rows,
                std::uint32_t(valid_pages && rows ? (rows - 1) % e8_decode::kRows + 1 : 0));
            asc_stcg(&tasks[task_index].lane, static_cast<std::uint32_t>(lane));
            asc_stcg(&tasks[task_index].reserved, std::uint32_t{0});
        }
    }
    const auto elements = layout.lanes * layout.groups * e8_decode::kPaddedHeads * e8_decode::kChannels;
    for (auto index = thread; index < elements; index += stride) {
        const auto channel = index % e8_decode::kChannels;
        const auto padded_head = index / e8_decode::kChannels;
        const auto local_head = padded_head % e8_decode::kPaddedHeads;
        const auto job = padded_head / e8_decode::kPaddedHeads;
        const auto lane = job / layout.groups;
        const auto head = job % layout.groups * e8_decode::kHeads + local_head;
        float value = 0.0f;
        if (local_head < e8_decode::kHeads && head < group_heads) {
            const auto token = lane / launch.kv_heads;
            const auto kv_head = lane % launch.kv_heads;
            value = ReadGlobal(query + (token * launch.heads + kv_head * group_heads + head) *
                e8_decode::kChannels + channel);
        }
        asc_stcg(padded + index, value);
    }
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(256) inline void Gather(
    __gm__ const std::uint16_t* padded, __gm__ std::uint16_t* output,
    __gm__ const float* padded_stats, __gm__ float* stats,
    std::uint32_t tokens, std::uint32_t heads, std::uint32_t kv_heads, std::uint64_t groups,
    std::uint32_t block, std::uint32_t grid) {
    const DecodeLaunch launch{tokens, heads, kv_heads, 0, 0, 0, 0, 0, 0};
    const ScratchLayout layout{0, 0, 0, 0, 0, 0, 0, groups, 0, 0};
    const std::uint64_t thread = std::uint64_t{block} * kThreads + threadIdx.x;
    const std::uint64_t stride = std::uint64_t{grid} * kThreads;
    const auto group_heads = launch.heads / launch.kv_heads;
    const auto elements = std::uint64_t{launch.tokens} * launch.heads * e8_decode::kChannels;
    for (auto index = thread; index < elements; index += stride) {
        const auto channel = index % e8_decode::kChannels;
        const auto head = index / e8_decode::kChannels;
        const auto token = head / launch.heads;
        const auto query_head = head % launch.heads;
        const auto lane = token * launch.kv_heads + query_head / group_heads;
        const auto local_head = query_head % group_heads;
        const auto padded_head = (lane * layout.groups + local_head / e8_decode::kHeads) *
            e8_decode::kHeads + local_head % e8_decode::kHeads;
        if (stats && channel == 0) {
            const auto offset = padded_head * e8_decode::kStatStride;
            asc_stcg(stats + head * 2, ReadGlobal(padded_stats + offset));
            asc_stcg(stats + head * 2 + 1, ReadGlobal(padded_stats + offset + e8_decode::kStatBlock));
        }
        asc_stcg(output + index, ReadGlobal(padded + padded_head * e8_decode::kChannels + channel));
    }
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(256) inline void Scatter(
    __gm__ const std::uint16_t* labels, __gm__ const float* scales,
    __gm__ const std::int64_t* slots, __gm__ std::uint8_t* keys, __gm__ std::uint8_t* values,
    std::uint32_t tokens, std::uint32_t kv_heads, std::uint32_t block_size, std::uint32_t num_blocks,
    std::uint32_t block, std::uint32_t grid) {
    const ScatterLaunch launch{tokens, kv_heads, block_size, num_blocks, 0};
    const auto row_count = std::uint64_t{launch.tokens} * launch.kv_heads;
    const auto elements = row_count * 2 * e8_packet_abi::kLabelsPerRow;
    const auto thread = std::uint64_t{block} * kThreads + threadIdx.x;
    const auto stride = std::uint64_t{grid} * kThreads;
    for (auto index = thread; index < elements; index += stride) {
        const auto coordinate_group = index % e8_packet_abi::kLabelsPerRow;
        const auto row = index / e8_packet_abi::kLabelsPerRow;
        const auto plane = row / row_count;
        const auto head = row % launch.kv_heads;
        const auto token = row % row_count / launch.kv_heads;
        const auto slot = ReadGlobal(slots + token);
        if (slot >= 0 && std::uint64_t(slot) < std::uint64_t{launch.num_blocks} * launch.block_size) {
            const auto packet = (std::uint64_t(slot) / e8_decode::kRows * launch.kv_heads + head) *
                e8_packet_abi::kPacketBytes;
            const auto packet_row = std::uint64_t(slot) % e8_decode::kRows;
            auto* destination = (plane ? values : keys) + packet;
            asc_stcg(reinterpret_cast<__gm__ std::uint16_t*>(destination) + packet_row *
                e8_packet_abi::kLabelsPerRow + coordinate_group, ReadGlobal(labels + index));
            if (coordinate_group == 0)
                asc_stcg(reinterpret_cast<__gm__ float*>(destination + e8_packet_abi::kScaleOffset) + packet_row, ReadGlobal(scales + row));
        }
    }
    asc_threadfence();
}

}

extern "C" __global__ __aicore__ void e8_prepare_serving(
    GM_ADDR query, GM_ADDR table, GM_ADDR lengths, GM_ADDR scratch,
    std::uint32_t tokens, std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t block_size,
    std::uint32_t num_blocks, std::uint32_t max_blocks, std::uint32_t splits,
    std::uint64_t offset_stride, std::uint64_t groups, std::uint64_t offset_bytes, std::uint64_t query_bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::InitSocState();
    e8_serving::InvalidateInputs(scratch);
    asc_vf_call<e8_serving::Prepare>(dim3(256),
        reinterpret_cast<__gm__ const float*>(query), reinterpret_cast<__gm__ const std::int32_t*>(table),
        reinterpret_cast<__gm__ const std::int32_t*>(lengths), reinterpret_cast<__gm__ std::uint8_t*>(scratch),
        tokens, heads, kv_heads, block_size, num_blocks, max_blocks, splits, offset_stride, groups,
        offset_bytes, query_bytes, AscendC::GetBlockIdx(), AscendC::GetBlockNum());
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
}

extern "C" __global__ __aicore__ void e8_gather_serving(
    GM_ADDR padded, GM_ADDR output, GM_ADDR padded_stats, GM_ADDR stats, std::uint32_t tokens, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint64_t groups) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::InitSocState();
    e8_serving::InvalidateInputs(padded);
    asc_vf_call<e8_serving::Gather>(dim3(256),
        reinterpret_cast<__gm__ const std::uint16_t*>(padded), reinterpret_cast<__gm__ std::uint16_t*>(output),
        reinterpret_cast<__gm__ const float*>(padded_stats), reinterpret_cast<__gm__ float*>(stats),
        tokens, heads, kv_heads, groups, AscendC::GetBlockIdx(), AscendC::GetBlockNum());
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
}

extern "C" __global__ __aicore__ void e8_scatter_packets(
    GM_ADDR labels, GM_ADDR scales, GM_ADDR slots, GM_ADDR keys, GM_ADDR values,
    std::uint32_t tokens, std::uint32_t kv_heads, std::uint32_t block_size, std::uint32_t num_blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::InitSocState();
    e8_serving::InvalidateInputs(labels);
    asc_vf_call<e8_serving::Scatter>(dim3(256),
        reinterpret_cast<__gm__ const std::uint16_t*>(labels), reinterpret_cast<__gm__ const float*>(scales),
        reinterpret_cast<__gm__ const std::int64_t*>(slots), reinterpret_cast<__gm__ std::uint8_t*>(keys),
        reinterpret_cast<__gm__ std::uint8_t*>(values), tokens, kv_heads,
        block_size, num_blocks, AscendC::GetBlockIdx(), AscendC::GetBlockNum());
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
}

#elif defined(ASCEND_MICRO_CANN_LAUNCH)
#include <algorithm>
#include <stdexcept>
#include "../../common/turboquant_capacity.h"
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void e8_prepare_serving(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t);
extern "C" __global__ __aicore__ void e8_gather_serving(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, std::uint32_t, std::uint32_t, std::uint32_t, std::uint64_t);
extern "C" __global__ __aicore__ void e8_scatter_packets(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t);

namespace {
std::uint32_t ServingCapacity(void* stream, std::uint32_t requested) {
    std::int32_t device = 0;
    if (aclrtGetDevice(&device) != ACL_SUCCESS || device < 0)
        throw std::runtime_error("E8 current device query failed");
    return std::min(requested, ascend_micro::fused_decode::decode_hardware_capacity(
        static_cast<std::uint32_t>(device), stream));
}
}

extern "C" void launch_e8_scatter(void* stream, const e8_serving::ScatterLaunch* launch,
                                  const e8_serving::ScatterBuffers* buffers) {
    if (!launch || !buffers || !launch->tokens || !launch->kv_heads || !launch->num_blocks ||
        !launch->aic_core_count || launch->aic_core_count > e8_serving::kMaxAicCores ||
        !e8_decode::valid_block_size(launch->block_size) ||
        !buffers->labels || !buffers->scales || !buffers->slots || !buffers->key_packets || !buffers->value_packets)
        throw std::invalid_argument("invalid E8 packet scatter launch");
    const auto grid = ServingCapacity(stream, launch->aic_core_count);
    e8_scatter_packets<<<grid, nullptr, stream>>>(
        static_cast<std::uint8_t*>(buffers->labels), static_cast<std::uint8_t*>(buffers->scales),
        static_cast<std::uint8_t*>(buffers->slots), static_cast<std::uint8_t*>(buffers->key_packets),
        static_cast<std::uint8_t*>(buffers->value_packets), launch->tokens, launch->kv_heads,
        launch->block_size, launch->num_blocks);
}

extern "C" void launch_e8_serving_decode(void* stream, const e8_serving::DecodeLaunch* launch,
                                         const e8_serving::DecodeBuffers* buffers) {
    launch_e8_serving_decode_stats(stream, launch, buffers, nullptr);
}

extern "C" void launch_e8_serving_decode_stats(void* stream, const e8_serving::DecodeLaunch* launch,
                                               const e8_serving::DecodeBuffers* buffers, void* stats) {
    if (!launch || !buffers || !e8_serving::valid_geometry(*launch) || !buffers->query ||
        !buffers->key_packets || !buffers->value_packets || !buffers->block_table || !buffers->context_lengths ||
        !buffers->scratch || !buffers->output)
        throw std::invalid_argument("invalid E8 serving decode launch");
    auto actual = *launch;
    actual.aic_core_count = ServingCapacity(stream, actual.aic_core_count);
    if (!e8_serving::valid_geometry(actual))
        throw std::invalid_argument("E8 Split-K exceeds the available single-wave core capacity");
    const auto layout = e8_serving::scratch_layout(actual);
    auto* scratch = static_cast<std::uint8_t*>(buffers->scratch);
    const auto grid = static_cast<std::uint32_t>(std::min(layout.lanes * actual.splits,
        std::uint64_t{actual.aic_core_count}));
    e8_prepare_serving<<<grid, nullptr, stream>>>(static_cast<std::uint8_t*>(buffers->query),
        static_cast<std::uint8_t*>(buffers->block_table), static_cast<std::uint8_t*>(buffers->context_lengths),
        scratch, actual.tokens, actual.heads, actual.kv_heads, actual.block_size, actual.num_blocks,
        actual.max_blocks, actual.splits, layout.offset_stride, layout.groups, layout.offsets, layout.query);
    e8_decode::Launch reader;
    reader.tiles = layout.tiles;
    reader.last_rows = e8_decode::kRows;
    reader.attention_scale = actual.attention_scale;
    reader.lanes = static_cast<std::uint32_t>(layout.lanes);
    reader.groups = static_cast<std::uint32_t>(layout.groups);
    reader.splits = actual.splits;
    reader.context_tiles = std::uint64_t{actual.max_blocks} * actual.block_size / e8_decode::kRows;
    reader.aic_core_count = actual.aic_core_count;
    const e8_decode::Buffers reader_buffers{buffers->key_packets, buffers->value_packets,
        scratch + layout.offsets, scratch + layout.query, scratch + layout.output, nullptr, nullptr, nullptr,
        scratch, actual.splits > 1 ? scratch + layout.workspace : nullptr};
    auto* padded_stats = stats ? scratch + layout.bytes : nullptr;
    launch_e8_fused_decode_stats(stream, &reader, &reader_buffers, padded_stats);
    e8_gather_serving<<<grid, nullptr, stream>>>(scratch + layout.output,
        static_cast<std::uint8_t*>(buffers->output), padded_stats, static_cast<std::uint8_t*>(stats),
        actual.tokens, actual.heads, actual.kv_heads, layout.groups);
}
#endif
