#pragma once

#include <cstddef>
#include <cstdint>

#include "e8_decode.hpp"

namespace e8_serving {

constexpr std::uint64_t kAlignment = 32;
constexpr std::uint32_t kMaxAicCores = 32;
constexpr std::uint64_t align_bytes(std::uint64_t bytes) {
    return (bytes + kAlignment - 1) / kAlignment * kAlignment;
}

struct DecodeLaunch {
    std::uint32_t tokens, heads, kv_heads, block_size, num_blocks, max_blocks;
    std::uint32_t splits, aic_core_count;
    float attention_scale;
};

struct DecodeBuffers {
    void *query, *key_packets, *value_packets, *block_table, *context_lengths;
    void *scratch, *output;
};

struct ScratchLayout {
    std::uint64_t tasks, offsets, query, output, workspace, bytes;
    std::uint64_t lanes, groups, tiles, offset_stride;
};

constexpr std::uint32_t split_capacity(std::uint32_t tokens, std::uint32_t kv_heads,
                                      std::uint32_t cores) {
    const auto workers = std::uint64_t{tokens} * kv_heads;
    return workers && cores / workers ? static_cast<std::uint32_t>(cores / workers) : 1;
}

constexpr bool valid_geometry(const DecodeLaunch& c) {
    const auto workers = std::uint64_t{c.tokens} * c.kv_heads;
    return c.tokens && c.heads && c.kv_heads && c.heads % c.kv_heads == 0 &&
        e8_decode::valid_block_size(c.block_size) && c.num_blocks && c.max_blocks &&
        c.aic_core_count && c.aic_core_count <= kMaxAicCores && c.splits &&
        c.splits <= split_capacity(c.tokens, c.kv_heads, c.aic_core_count) &&
        workers <= UINT32_MAX && std::uint64_t{c.tokens} * c.heads <= UINT32_MAX &&
        std::uint64_t{c.max_blocks} * c.block_size <= INT32_MAX &&
        c.attention_scale > 0 && c.attention_scale <= 3.4028235e38f;
}

constexpr ScratchLayout scratch_layout(const DecodeLaunch& c) {
    if (!valid_geometry(c)) return {};
    ScratchLayout layout{};
    layout.lanes = std::uint64_t{c.tokens} * c.kv_heads;
    layout.groups = (std::uint64_t{c.heads} / c.kv_heads + e8_decode::kHeads - 1) / e8_decode::kHeads;
    layout.tiles = ((std::uint64_t{c.max_blocks} + c.splits - 1) / c.splits) *
        (c.block_size / e8_decode::kRows);
    layout.offset_stride = (layout.tiles + 3) / 4 * 4;
    layout.offsets = align_bytes(layout.lanes * c.splits * sizeof(e8_decode::Task));
    layout.query = align_bytes(layout.offsets + layout.lanes * c.splits * layout.offset_stride * sizeof(std::uint64_t));
    layout.output = align_bytes(layout.query + layout.lanes * layout.groups * e8_decode::kPaddedHeads *
        e8_decode::kChannels * sizeof(float));
    layout.workspace = align_bytes(layout.output + layout.lanes * layout.groups * e8_decode::kHeads *
        e8_decode::kChannels * sizeof(std::uint16_t));
    layout.bytes = align_bytes(layout.workspace + e8_decode::workspace_floats(
        static_cast<std::uint32_t>(layout.lanes), static_cast<std::uint32_t>(layout.groups), c.splits) * sizeof(float));
    return layout;
}

constexpr std::uint64_t stats_scratch_bytes(const ScratchLayout& layout) {
    return layout.bytes + layout.lanes * layout.groups * e8_decode::kHeads *
        e8_decode::kStatStride * sizeof(float);
}

struct ScatterLaunch {
    std::uint32_t tokens, kv_heads, block_size, num_blocks, aic_core_count;
};

struct ScatterBuffers {
    void *labels, *scales, *slots, *key_packets, *value_packets;
};

}

extern "C" void launch_e8_serving_decode(void* stream, const e8_serving::DecodeLaunch* launch,
                                         const e8_serving::DecodeBuffers* buffers);
extern "C" void launch_e8_scatter(void* stream, const e8_serving::ScatterLaunch* launch,
                                  const e8_serving::ScatterBuffers* buffers);

extern "C" void launch_e8_serving_decode_stats(void* stream, const e8_serving::DecodeLaunch* launch,
                                               const e8_serving::DecodeBuffers* buffers, void* stats);
