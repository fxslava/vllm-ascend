#ifndef TURBOQUANT_HOST_TILING_H
#define TURBOQUANT_HOST_TILING_H

#include <cstddef>
#include <cstdint>
#include "turboquant_splitk_contract.hpp"

namespace ascend_micro::fused_decode {

constexpr std::uint32_t kDecodeTileRows = 64;
constexpr std::uint32_t kDecodeTileRowsShift = 6;
constexpr std::uint32_t kDecodeMaxSplits = 64;
static_assert(kDecodeTileRows == (1u << kDecodeTileRowsShift));

#if !defined(__CCE_AICORE__)



struct DecodePageSlice {
    std::uint64_t first_page, pages, first_tile, tiles;
    std::uint32_t tail_rows;
};
constexpr DecodePageSlice decode_page_slice(std::uint64_t length, std::uint32_t block,
                                            std::uint32_t splits, std::uint32_t split)
{
    if (!block || block % kDecodeTileRows || (block & (block - 1)) ||
        !splits || split >= splits) return {};
    const auto pages = length / block + (length % block != 0);
    const auto range = turboquant_splitk::Partition(pages, splits, split);
    const auto end_page = range.begin + range.count;
    const auto begin = range.begin == pages ? length : range.begin * block;
    const auto end = end_page == pages ? length : end_page * block;
    const auto rows = end - begin;
    return {range.begin, range.count, range.begin * (block / kDecodeTileRows),
        rows / kDecodeTileRows + (rows % kDecodeTileRows != 0),
        static_cast<std::uint32_t>(rows % kDecodeTileRows)};
}
#endif

struct alignas(64) TurboQuantDecodeTilingData {
    std::uint32_t num_tiles;
    std::uint32_t regular_tiles;
    std::uint32_t tail_rows;
    std::uint32_t block_start_idx;
    std::uint32_t blocks_in_split;
    std::uint32_t head_dim;
    std::uint32_t group_heads;
    std::uint32_t split_k;

    std::uint32_t tile_origin;

    std::uint32_t tiles_per_page_shift;
    std::uint32_t flags;

    std::uint32_t chunks_per_group;
    std::uint32_t reserved[4];
};
static_assert(sizeof(TurboQuantDecodeTilingData) == 64, "the descriptor is one 64-byte line");
static_assert(alignof(TurboQuantDecodeTilingData) == 64, "64-byte aligned, as the contract says");

constexpr std::uint32_t kDecodeSplitLive = 1u << 0;
constexpr std::uint32_t kDecodeSplitCarriesTail = 1u << 1;
constexpr std::uint32_t kDecodeBalancedDispatch = 1u << 2;

struct DecodeWorkRange {
    std::uint32_t begin;
    std::uint32_t count;
};

#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr DecodeWorkRange decode_balanced_range(const std::uint32_t items,
                                                 const std::uint32_t grid,
                                                 const std::uint32_t block)
{
    if (!grid || block >= grid) return {items, 0};
    const std::uint32_t width = items / grid;
    const std::uint32_t remainder = items % grid;
    return {block * width + (block < remainder ? block : remainder),
            width + (block < remainder ? 1u : 0u)};
}

enum DecodeTilingWord : std::uint32_t {
    kTilingWordNumTiles = 0,
    kTilingWordRegularTiles = 1,
    kTilingWordTailRows = 2,
    kTilingWordBlockStart = 3,
    kTilingWordBlocksInSplit = 4,
    kTilingWordHeadDim = 5,
    kTilingWordGroupHeads = 6,
    kTilingWordSplitK = 7,
    kTilingWordTileOrigin = 8,
    kTilingWordTilesPerPageShift = 9,
    kTilingWordFlags = 10,
    kTilingWordChunksPerGroup = 11,
};
constexpr std::uint32_t kDecodeTilingWords =
    sizeof(TurboQuantDecodeTilingData) / sizeof(std::uint32_t);
static_assert(kDecodeTilingWords == 16);

struct alignas(32) TurboQuantDecodeDispatch {
    std::uint32_t token;
    std::uint32_t kv_head;
    std::uint32_t split;
    std::uint32_t chunk;
    std::uint32_t reduce_token;
    std::uint32_t reduce_head;
    std::uint32_t reduce_token_hi;
    std::uint32_t reduce_head_hi;
};
static_assert(sizeof(TurboQuantDecodeDispatch) == 32);
constexpr std::uint32_t kDecodeDispatchWords =
    sizeof(TurboQuantDecodeDispatch) / sizeof(std::uint32_t);
static_assert(kDecodeDispatchWords == 8);

constexpr std::size_t decode_tiling_words(const std::uint32_t tokens, const std::uint32_t splits,
                                          const std::uint32_t grid)
{
    return static_cast<std::size_t>(tokens) * splits * kDecodeTilingWords +
           static_cast<std::size_t>(grid) * kDecodeDispatchWords;
}
constexpr std::size_t decode_tiling_bytes(const std::uint32_t tokens, const std::uint32_t splits,
                                          const std::uint32_t grid)
{
    return decode_tiling_words(tokens, splits, grid) * sizeof(std::uint32_t);
}

constexpr std::uint32_t decode_dispatch_word_base(const std::uint32_t tokens,
                                                  const std::uint32_t splits)
{
    return tokens * splits * kDecodeTilingWords;
}

enum class DecodeTilingStatus : std::uint32_t {
    kOk = 0,
    kBadGeometry,
    kPageSizeNotPow2,
    kUnmappedPage,

    kContextOutOfRange,
    kProbeOutOfRange,
};

const char *decode_tiling_status_text(DecodeTilingStatus status);

struct DecodeTilingRequest {
    std::uint32_t tokens = 1;
    std::uint32_t num_heads = 16;
    std::uint32_t num_kv_heads = 1;
    std::uint32_t head_dim = 256;
    std::uint32_t block_size = 128;
    std::uint32_t max_blocks = 8;
    std::uint32_t splits = 1;
    std::uint32_t heads_per_task = 16;
    std::uint32_t tasks_per_block = 1;
    std::uint32_t reduce_tasks_per_block = 16;
    std::uint32_t grid = 1;
    std::uint32_t fused_context_limit = 4096;

    std::uint32_t probe_page = UINT32_MAX;
    std::uint32_t probe_tile = 0;
    bool balanced_dispatch = false;
};

DecodeTilingStatus build_decode_tiling(const DecodeTilingRequest &r,
                                       const std::int32_t *context_lengths,
                                       const std::int32_t *block_table, void *out);

#if !defined(__CCE_AICORE__)
struct DecodeLaunchSplit {
    std::uint32_t grid;
    std::uint32_t tasks_per_block;
    std::uint32_t reduce_tasks_per_block;
    std::uint32_t prologue_vectors_per_block;
    std::uint32_t chunks_per_group;
    std::uint32_t tasks;
};

struct DecodeLaunchPlan {
    DecodeTilingRequest request;
    DecodeLaunchSplit launch{};
    std::size_t tiling_words = 0;
    std::size_t workspace_floats = 0;
    std::size_t query_rot_floats = 0;
    bool valid = false;
};

inline DecodeLaunchPlan decode_launch_plan(const DecodeTilingRequest &request,
                                             const std::uint32_t aic_capacity,
                                             const bool explicit_splits)
{
    DecodeLaunchPlan plan{};
    plan.request = request;
    plan.request.balanced_dispatch = true;
    if (!aic_capacity || !request.num_heads || !request.num_kv_heads ||
        request.num_heads % request.num_kv_heads || request.head_dim != 256 ||
        !request.block_size || request.block_size % kDecodeTileRows ||
        (request.block_size & (request.block_size - 1)) || !request.max_blocks ||
        !request.heads_per_task || request.heads_per_task > 16 ||
        (explicit_splits && !request.splits))
        return plan;

    plan.request.splits = explicit_splits ? request.splits : 1;
    plan.request.grid = 0;
    plan.request.tasks_per_block = 0;
    plan.request.reduce_tasks_per_block = 0;
    if (!request.tokens) {
        plan.valid = true;
        return plan;
    }

    const std::uint64_t workers = static_cast<std::uint64_t>(request.tokens) * request.num_kv_heads;
    const std::uint64_t vectors = static_cast<std::uint64_t>(request.tokens) * request.num_heads;
    if (workers > UINT32_MAX || vectors > UINT32_MAX) return plan;
    const std::uint32_t splits = explicit_splits ? request.splits :
        workers >= aic_capacity ? 1u : static_cast<std::uint32_t>(aic_capacity / workers);
    if (splits > kDecodeMaxSplits) return plan;
    const std::uint64_t split_workers = workers * splits;
    const std::uint32_t grid = split_workers >= aic_capacity ? aic_capacity :
        static_cast<std::uint32_t>(split_workers);
    const std::uint32_t group = request.num_heads / request.num_kv_heads;
    const std::uint32_t heads_per_task = request.heads_per_task < group ? request.heads_per_task : group;
    const std::uint32_t chunks = group / heads_per_task + (group % heads_per_task != 0);
    if (workers > UINT32_MAX / splits || workers * splits > UINT32_MAX / chunks)
        return plan;
    const auto tasks = static_cast<std::uint32_t>(workers * splits * chunks);
    const auto task_share = tasks / grid + (tasks % grid != 0);
    const auto vector_share = static_cast<std::uint32_t>(vectors / grid + (vectors % grid != 0));
    if (static_cast<std::uint64_t>(grid) * task_share > UINT32_MAX ||
        static_cast<std::uint64_t>(grid) * vector_share > UINT32_MAX)
        return plan;
    const std::uint64_t descriptors = static_cast<std::uint64_t>(request.tokens) * splits;
    const std::uint64_t record_width = static_cast<std::uint64_t>(request.head_dim) + 16u;
    if (descriptors > UINT32_MAX / kDecodeTilingWords) return plan;
    const std::uint64_t words = descriptors * kDecodeTilingWords +
        static_cast<std::uint64_t>(grid) * kDecodeDispatchWords;
    if (words > UINT32_MAX || words > SIZE_MAX / sizeof(std::uint32_t) ||
        vectors > SIZE_MAX / splits || vectors * splits > SIZE_MAX / record_width ||
        vectors > SIZE_MAX / request.head_dim)
        return plan;

    plan.request.splits = splits;
    plan.request.grid = grid;
    plan.request.tasks_per_block = task_share;
    plan.request.reduce_tasks_per_block = vector_share;
    plan.launch = {grid, task_share, vector_share, vector_share, chunks, tasks};
    plan.tiling_words = static_cast<std::size_t>(words);
    plan.workspace_floats = static_cast<std::size_t>(vectors * splits * record_width);
    plan.query_rot_floats = static_cast<std::size_t>(vectors) * request.head_dim;
    plan.valid = true;
    return plan;
}

inline DecodeLaunchPlan decode_capacity_plan(const DecodeTilingRequest &request,
                                               const std::uint32_t aic_capacity)
{
    return decode_launch_plan(request, aic_capacity, false);
}

inline DecodeLaunchPlan decode_explicit_capacity_plan(const DecodeTilingRequest &request,
                                                        const std::uint32_t aic_capacity)
{
    return decode_launch_plan(request, aic_capacity, true);
}

inline DecodeLaunchSplit decode_launch_split(const DecodeTilingRequest &r, const std::uint32_t max_grid)
{
    const auto ceil_div = [](const std::uint32_t a, const std::uint32_t b) -> std::uint32_t {
        return b ? (a + b - 1) / b : 0;
    };
    const std::uint32_t group_heads = r.num_kv_heads ? r.num_heads / r.num_kv_heads : r.num_heads;

    std::uint32_t heads_per_task = r.heads_per_task > group_heads ? group_heads : r.heads_per_task;
    if (!heads_per_task) heads_per_task = 1;

    DecodeLaunchSplit s{};
    s.chunks_per_group = ceil_div(group_heads, heads_per_task);
    s.tasks = r.tokens * r.num_kv_heads * r.splits * s.chunks_per_group;
    const std::uint32_t reduce_total = r.tokens * r.num_heads;

    const std::uint32_t live_tasks = s.tasks ? s.tasks : 1u;
    s.grid = live_tasks < max_grid ? live_tasks : max_grid;
    s.tasks_per_block = ceil_div(s.tasks, s.grid);
    s.reduce_tasks_per_block = ceil_div(reduce_total, s.grid);
    s.prologue_vectors_per_block = s.reduce_tasks_per_block;
    return s;
}

template <typename LaunchT>
inline DecodeTilingRequest decode_tiling_request(const LaunchT &c)
{
    DecodeTilingRequest r;
    r.tokens = c.tokens;
    r.num_heads = c.heads;
    r.num_kv_heads = c.kv_heads;
    r.head_dim = c.head_size;
    r.block_size = c.block_size;
    r.max_blocks = c.max_blocks;
    r.splits = c.splits;
    r.heads_per_task = c.heads_per_task;
    r.tasks_per_block = c.tasks_per_block;
    r.reduce_tasks_per_block = c.reduce_tasks_per_block;
    r.grid = c.grid;
    r.fused_context_limit = c.fused_context_limit;
    r.probe_page = c.probe_page;
    r.probe_tile = c.probe_tile;
    return r;
}

template <typename LaunchT>
inline std::size_t decode_tiling_bytes_for(const LaunchT &c)
{
    return decode_tiling_bytes(c.tokens, c.splits, c.grid);
}

#endif

}

#endif
