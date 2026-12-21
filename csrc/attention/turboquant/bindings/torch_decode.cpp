#include "torch_bindings_internal.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>

#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "../common/e8_component.hpp"
#include "../common/e8_decode.hpp"
#include "../common/e8_serving.hpp"
#include "../common/turboquant_capacity.h"
#include "../common/turboquant_launch.h"
#include "../common/turboquant_tiling.h"

namespace vllm_ascend::turboquant_bindings {
namespace {
namespace tiling = ::ascend_micro::fused_decode;

constexpr std::int64_t kDecodeMaxKvHeads = 8;
constexpr std::int64_t kDecodeMaxSplits = 64;
constexpr std::int64_t kDecodeMaxHeadsPerTask = 16;

constexpr std::int64_t kCodecEarlyStages = 3;
constexpr std::int64_t kCodecLevels = 16;
constexpr std::int64_t kCodecPoolWordsPerChannel = 9;

inline ::ascend_micro::fused_decode::DecodeTilingRequest decode_request(
    const std::int64_t num_tokens, const std::int64_t num_heads, const std::int64_t num_kv_heads,
    const std::int64_t head_size, const std::int64_t block_size, const std::int64_t max_blocks,
    const std::int64_t num_splits, const std::int64_t heads_per_task) {
    TORCH_CHECK(num_tokens >= 0 && num_tokens <= UINT32_MAX && num_heads > 0 &&
                    num_heads <= UINT32_MAX && num_kv_heads > 0 && num_kv_heads <= kDecodeMaxKvHeads &&
                    head_size > 0 && head_size <= UINT32_MAX && block_size > 0 &&
                    block_size <= UINT32_MAX && max_blocks > 0 && max_blocks <= UINT32_MAX &&
                    num_splits > 0 && num_splits <= kDecodeMaxSplits && heads_per_task > 0 &&
                    heads_per_task <= kDecodeMaxHeadsPerTask,
                "native decode geometry exceeds the supported descriptor ranges");
    ::ascend_micro::fused_decode::DecodeTilingRequest r;
    r.tokens = static_cast<std::uint32_t>(num_tokens);
    r.num_heads = static_cast<std::uint32_t>(num_heads);
    r.num_kv_heads = static_cast<std::uint32_t>(num_kv_heads);
    r.head_dim = static_cast<std::uint32_t>(head_size);
    r.block_size = static_cast<std::uint32_t>(block_size);
    r.max_blocks = static_cast<std::uint32_t>(max_blocks);
    r.splits = static_cast<std::uint32_t>(num_splits);
    r.heads_per_task = static_cast<std::uint32_t>(heads_per_task);
    r.fused_context_limit = ::vllm_ascend::turboquant::kFusedContextLimit;
    return r;
}

inline std::uint32_t decode_capacity(const at::Tensor& destination, std::int64_t requested,
                                      const char* op) {
    TORCH_CHECK(requested >= 0 && requested <= UINT32_MAX, op,
                ": aic_core_count must fit a positive uint32 capacity");
    if (destination.device().is_cpu()) {
        TORCH_CHECK(requested > 0, op, ": CPU tiling requires an explicit aic_core_count");
        return static_cast<std::uint32_t>(requested);
    }
    const auto available = npu_turboquant_aic_capacity(destination.get_device());
    TORCH_CHECK(requested == 0 || requested == available, op,
                ": aic_core_count differs from the device capacity: ", requested, " versus ", available);
    return static_cast<std::uint32_t>(available);
}

enum class CachedConstant : int {
    kBasisPool = 0,
    kModeTables = 1,
};

using ConstantKey = std::tuple<CachedConstant, std::int64_t, c10::DeviceIndex>;

inline at::Tensor cached_constant(const CachedConstant which, const std::int64_t head_size,
                                  const at::Device& device, const std::function<at::Tensor()>& build) {
    static std::mutex guard;
    static std::map<ConstantKey, at::Tensor> cache;
    const ConstantKey key{which, head_size, device.index()};
    const std::lock_guard<std::mutex> held(guard);
    auto found = cache.find(key);
    if (found != cache.end() && found->second.device() == device) {
        return found->second;
    }
    at::Tensor built = build();
    cache[key] = built;
    return built;
}
}

std::int64_t npu_turboquant_aic_capacity(std::int64_t device_index) {
    TORCH_CHECK(device_index >= 0 && device_index <= INT8_MAX,
                "npu_turboquant_aic_capacity: invalid device index ", device_index);
    const auto device = static_cast<std::uint32_t>(device_index);
    const auto stream = c10_npu::getCurrentNPUStream(static_cast<c10::DeviceIndex>(device_index)).stream();
    return tiling::decode_hardware_capacity(device, stream);
}

void npu_turboquant_fused_decode(at::Tensor& query, at::Tensor& pi_signs, at::Tensor& rot_tables,
                                 at::Tensor& h16, const std::optional<at::Tensor>& gate,
                                 at::Tensor& key_cache, at::Tensor& value_cache, at::Tensor& scale_cache,
                                 at::Tensor& block_tables, at::Tensor& context_lens, at::Tensor& tiling,
                                 at::Tensor& workspace, at::Tensor& query_rot, at::Tensor& output,
                                 int64_t num_heads, int64_t num_kv_heads, int64_t num_splits,
                                 int64_t heads_per_task, int64_t output_stage, double scale,
                                 double inv_sqrt_len, int64_t decode_unpack, int64_t fused_context_limit) {
    constexpr const char* op = "npu_turboquant_fused_decode";
    TORCH_CHECK(fused_context_limit >= 0 && fused_context_limit <= INT32_MAX, op,
                ": fused_context_limit must be in [0, INT32_MAX], got ", fused_context_limit);

    TORCH_CHECK(decode_unpack == static_cast<int64_t>(layout::DecodeUnpack::kNative) ||
                    decode_unpack == static_cast<int64_t>(layout::DecodeUnpack::kLloydMaxLut),
                op, ": decode_unpack is 0 (kNative) or 3 (kLloydMaxLut), got ", decode_unpack);

    TORCH_CHECK(query.dim() == 3 && output.dim() == 3, op,
                ": query and output must be [num_tokens, num_heads, head_size]");
    TORCH_CHECK(query.sizes() == output.sizes(), op, ": query and output must have the same shape");
    TORCH_CHECK(query.is_contiguous() && output.is_contiguous(), op, ": query and output must be contiguous");
    TORCH_CHECK(query.scalar_type() == output.scalar_type(), op,
                ": query and output must share an element type, got ", query.scalar_type(), " and ",
                output.scalar_type());
    TORCH_CHECK(query.scalar_type() == at::kHalf || query.scalar_type() == at::kBFloat16, op,
                ": the operator has kernel instances for fp16 and bf16 only, got ", query.scalar_type());
    TORCH_CHECK(query.data_ptr() != output.data_ptr(), op, ": query and output alias at ", query.data_ptr(),
                "; the decode reads the query while it writes output, so an in-place call would "
                "overwrite operands still in flight");

    const std::int64_t num_tokens = query.size(0);
    const std::int64_t head_size = query.size(2);
    TORCH_CHECK(query.size(1) == num_heads, op, ": query has ", query.size(1), " heads, num_heads says ",
                num_heads);

    TORCH_CHECK(head_size == kDecodeHeadSize, op, ": the fused decode is specialised to head_size ",
                kDecodeHeadSize, ", got ", head_size);
    TORCH_CHECK(num_kv_heads > 0 && num_kv_heads <= kDecodeMaxKvHeads, op, ": num_kv_heads must be 1..",
                kDecodeMaxKvHeads, ", got ", num_kv_heads);
    TORCH_CHECK(num_heads > 0 && num_heads % num_kv_heads == 0, op, ": num_heads (", num_heads,
                ") must be a positive multiple of num_kv_heads (", num_kv_heads, ")");
    TORCH_CHECK(num_splits > 0 && num_splits <= kDecodeMaxSplits, op, ": num_splits must be 1..",
                kDecodeMaxSplits, ", got ", num_splits);
    TORCH_CHECK(heads_per_task > 0 && heads_per_task <= kDecodeMaxHeadsPerTask, op,
                ": heads_per_task must be 1..", kDecodeMaxHeadsPerTask, ", got ", heads_per_task);
    TORCH_CHECK(output_stage >= 0 && output_stage <= 2, op,
                ": output_stage names a TurboQuantOutputStage (0 rotated basis, 1 unrotated, 2 gated), got ",
                output_stage);
    TORCH_CHECK(
        output_stage != static_cast<int64_t>(layout::TurboQuantOutputStage::kGated) || gate.has_value(), op,
        ": output_stage 2 divides by 1 + exp(-gate) and needs the gate buffer");

    TORCH_CHECK(key_cache.dim() == 4 && key_cache.sizes() == value_cache.sizes(), op,
                ": the packed planes must both be 4-D and identically shaped");
    TORCH_CHECK(key_cache.scalar_type() == at::kChar && value_cache.scalar_type() == at::kChar, op,
                ": the packed planes are int8 nibble pairs");
    TORCH_CHECK(scale_cache.scalar_type() == at::kFloat, op, ": the scale plane is fp32");
    TORCH_CHECK(key_cache.is_contiguous() && value_cache.is_contiguous() && scale_cache.is_contiguous(), op,
                ": every cache plane must be contiguous; the device addresses them as flat runs");
    const std::int64_t num_blocks = key_cache.size(0);
    const std::int64_t block_size = key_cache.size(1);
    TORCH_CHECK(key_cache.size(2) == num_kv_heads && key_cache.size(3) == head_size / 2, op,
                ": packed plane is [", num_blocks, ", ", block_size, ", ", key_cache.size(2), ", ",
                key_cache.size(3), "], expected [..., ", num_kv_heads, ", ", head_size / 2,
                "] from the scalar geometry");
    TORCH_CHECK(num_blocks > 0 && num_blocks <= static_cast<std::int64_t>(UINT32_MAX), op,
                ": the cache plane holds ", num_blocks,
                " pages, which the device's uint32 page "
                "index cannot name");
    TORCH_CHECK((2 * num_kv_heads) % 8 == 0, op,
                ": the slot-major scale plane needs 2 * num_kv_heads to be a multiple of 8, got ",
                num_kv_heads, " KV heads, whose NzScaleSlotFloats record is ",
                layout::NzScaleSlotFloats(static_cast<std::uint32_t>(num_kv_heads)),
                " floats while the physical plane holds only 2 * num_kv_heads");
    const std::int64_t scale_floats =
        static_cast<std::int64_t>(layout::NzScaleSlotFloats(static_cast<std::uint32_t>(num_kv_heads))) *
        num_blocks * block_size;
    TORCH_CHECK(scale_cache.numel() >= scale_floats, op, ": the scale plane holds ", scale_cache.numel(),
                " floats, needs at least ", scale_floats, " (", num_blocks, " blocks x ", block_size,
                " tokens x ", layout::NzScaleSlotFloats(static_cast<std::uint32_t>(num_kv_heads)),
                " floats a slot)");
    TORCH_CHECK(
        block_size > 0 && block_size % layout::kCubeTileRows == 0 && (block_size & (block_size - 1)) == 0, op,
        ": the closed-form tile cursor needs block_size to be a power-of-two multiple of ",
        layout::kCubeTileRows, ", got ", block_size,
        ". The NZ-tiled plane this operator reads strides its tile rows by ", layout::kCubeTileRows,
        ", so a smaller page cannot address it at all.");

    TORCH_CHECK(block_tables.dim() == 2 && block_tables.scalar_type() == at::kInt, op,
                ": block_tables must be an int32 [num_tokens, max_blocks_per_seq]");
    TORCH_CHECK(block_tables.is_contiguous(), op,
                ": block_tables must be contiguous; the device indexes it as token * max_blocks");
    TORCH_CHECK(block_tables.size(0) >= num_tokens, op, ": block_tables has ", block_tables.size(0),
                " rows for ", num_tokens, " tokens");
    const std::int64_t max_blocks_per_seq = block_tables.size(1);
    TORCH_CHECK(max_blocks_per_seq > 0, op, ": block_tables has no columns");
    TORCH_CHECK(context_lens.scalar_type() == at::kInt && context_lens.dim() == 1 &&
                    context_lens.size(0) >= num_tokens,
                op, ": context_lens must be an int32 [num_tokens], got ", context_lens.scalar_type(), " ",
                context_lens.sizes());

    TORCH_CHECK(pi_signs.scalar_type() == at::kFloat && pi_signs.numel() == head_size, op,
                ": pi_signs must be ", head_size, " fp32 entries, got ", pi_signs.numel());
    check_tables(rot_tables, head_size, op, "rot_tables");
    TORCH_CHECK(h16.scalar_type() == at::kHalf &&
                    h16.numel() == static_cast<std::int64_t>(layout::kRotateQH16Elements),
                op, ": h16 is the Cube's resident ", layout::kRotateQH16Elements,
                "-element fp16 sign matrix (16x16, +-1), got ", h16.scalar_type(), " with ", h16.numel(),
                " elements");

    const tiling::DecodeTilingRequest request =
        decode_request(num_tokens, num_heads, num_kv_heads, head_size, block_size, max_blocks_per_seq,
                       num_splits, heads_per_task);
    const auto plan = tiling::decode_explicit_capacity_plan(request, decode_capacity(query, 0, op));
    TORCH_CHECK(plan.valid && plan.launch.tasks > 0, op, ": invalid hardware-aware decode plan");
    const auto& split = plan.launch;
    const std::int64_t grid = split.grid;
    const std::int64_t tasks_per_block = split.tasks_per_block;
    const std::int64_t reduce_tasks_per_block = split.reduce_tasks_per_block;
    const std::int64_t prologue_vectors_per_block = split.prologue_vectors_per_block;
    const std::int64_t prologue_cube_chunk_vectors =
        prologue_vectors_per_block >= static_cast<std::int64_t>(layout::kQueryBasisMinCubeVectors)
            ? static_cast<std::int64_t>(layout::kQueryBasisCubeVectors)
            : 0;

    TORCH_CHECK(context_lens.device() == query.device(), op, ": context_lens is on ", context_lens.device(),
                " but the query is on ", query.device(),
                ". The operator does not copy it: a host-to-device copy here would run once per "
                "layer per step and is illegal on a capturing stream. Pass the metadata's "
                "turboquant_context_lens.");
    TORCH_CHECK(context_lens.is_contiguous(), op,
                ": context_lens must be contiguous; the device reads it as a flat int32 run");

    const std::int64_t tiling_words =
        static_cast<std::int64_t>(tiling::decode_tiling_words(request.tokens, request.splits, split.grid));
    TORCH_CHECK(tiling.scalar_type() == at::kInt && tiling.is_contiguous() && tiling.dim() == 1, op,
                ": tiling must be a contiguous 1-D int32 buffer, got ", tiling.scalar_type(), " ",
                tiling.sizes());
    TORCH_CHECK(tiling.numel() >= tiling_words, op, ": tiling holds ", tiling.numel(),
                " int32 words; this launch needs ", tiling_words, " (", request.tokens, " tokens x ",
                request.splits, " splits of descriptors, then ", split.grid, " dispatch records)");
    TORCH_CHECK(tiling.device() == query.device(), op, ": tiling is on ", tiling.device(),
                " but the query is on ", query.device());
    TORCH_CHECK(
        reinterpret_cast<std::uintptr_t>(tiling.data_ptr()) % alignof(tiling::TurboQuantDecodeTilingData) ==
            0,
        op, ": the tiling buffer is not ", alignof(tiling::TurboQuantDecodeTilingData), "-byte aligned");

    const std::int64_t workspace_floats =
        num_tokens * num_heads * num_splits * (head_size + static_cast<std::int64_t>(layout::kPartialTail));
    TORCH_CHECK(workspace.scalar_type() == at::kFloat && workspace.is_contiguous(), op,
                ": workspace must be contiguous fp32, got ", workspace.scalar_type());
    TORCH_CHECK(workspace.numel() == workspace_floats, op, ": workspace holds ", workspace.numel(),
                " floats, this launch needs exactly ", workspace_floats, " (", num_tokens, " x ", num_heads,
                " x ", num_splits, " x (", head_size, " + ", layout::kPartialTail, "))");
    TORCH_CHECK(workspace.device() == query.device(), op, ": workspace is on ", workspace.device(),
                " but the query is on ", query.device());

    const std::int64_t query_rot_floats = num_tokens * num_heads * head_size;
    TORCH_CHECK(query_rot.scalar_type() == at::kFloat && query_rot.is_contiguous(), op,
                ": query_rot must be contiguous fp32, got ", query_rot.scalar_type());
    TORCH_CHECK(query_rot.numel() == query_rot_floats, op, ": query_rot holds ", query_rot.numel(),
                " floats, this launch needs exactly ", query_rot_floats);
    TORCH_CHECK(query_rot.device() == query.device(), op, ": query_rot is on ", query_rot.device(),
                " but the query is on ", query.device());

    check_burst_aligned(tiling, op, "tiling");
    check_burst_aligned(workspace, op, "workspace");
    check_burst_aligned(query_rot, op, "query_rot");

    const std::int64_t basis_pool_words = kCodecPoolWordsPerChannel * head_size + kCodecLevels;
    TORCH_CHECK(basis_pool_words * 4 % static_cast<std::int64_t>(kGmBurstBytes) == 0, op,
                ": the basis codec pool is ", basis_pool_words * 4, " bytes, not a whole number of ",
                kGmBurstBytes, "-byte bursts");
    const at::Tensor basis_pool = cached_constant(CachedConstant::kBasisPool, head_size, query.device(), [&] {
        at::Tensor host = at::zeros({basis_pool_words}, at::TensorOptions().dtype(at::kInt));
        std::int32_t* words = host.data_ptr<std::int32_t>();
        std::int64_t at_word = 0;
        for (std::int64_t stage = 0; stage < kCodecEarlyStages; ++stage) {
            const std::int64_t stride = std::int64_t{1} << stage;
            for (std::int64_t i = 0; i < head_size; ++i) {
                const float sign = (i & stride) == 0 ? 1.0f : -1.0f;
                std::memcpy(&words[at_word + i], &sign, sizeof(float));
            }
            at_word += head_size;
            for (std::int64_t i = 0; i < head_size; ++i)
                words[at_word + i] = static_cast<std::int32_t>((i ^ stride) * sizeof(float));
            at_word += head_size;
        }
        TORCH_CHECK(at_word == 2 * kCodecEarlyStages * head_size, op,
                    ": the basis pool's early-stage span is ", at_word, " words, expected ",
                    2 * kCodecEarlyStages * head_size);
        return host.to(query.device(), false);
    });
    check_burst_aligned(basis_pool, op, "basis codec pool");

    const at::Tensor mode_tables = cached_constant(CachedConstant::kModeTables, 0, query.device(), [&] {
        at::Tensor host = at::zeros({static_cast<std::int64_t>(layout::kMinBurstBytes) / 4},
                                    at::TensorOptions().dtype(at::kInt));
        std::int32_t* words = host.data_ptr<std::int32_t>();
        using LloydMax = layout::TurboQuantLloydMaxTraits<layout::TurboQuantMode::KV4_FP8>;
        for (std::int64_t i = 0; i < LloydMax::kLevels; ++i)
            std::memcpy(&words[i], &LloydMax::kCentroids[i], sizeof(float));
        return host.to(query.device(), false);
    });

    TORCH_CHECK(query.scalar_type() == at::kBFloat16, op, ": the fused decode is bf16 only, got ",
                query.scalar_type(), "; there is no fp16 kernel instance to dispatch to");
    const AscendType element_type = AscendType::BF16;

    aclrtStream stream = c10_npu::getCurrentNPUStream(query.get_device()).stream();
    turboquant_mm_fused_decode_opt_raw_query_impl(
        static_cast<std::int32_t>(layout::TurboQuantMode::KV4_FP8), element_type, stream,
        static_cast<std::uint32_t>(grid), query.data_ptr(), pi_signs.data_ptr(), basis_pool.data_ptr(),
        h16.data_ptr(), gate.has_value() ? gate->data_ptr() : nullptr, query_rot.data_ptr(),
        key_cache.data_ptr(), value_cache.data_ptr(), scale_cache.data_ptr(), block_tables.data_ptr(),
        context_lens.data_ptr(), mode_tables.data_ptr(), workspace.data_ptr(), output.data_ptr(),
        tiling.data_ptr(), static_cast<std::uint32_t>(num_tokens), static_cast<std::uint32_t>(num_heads),
        static_cast<std::uint32_t>(num_kv_heads), static_cast<std::uint32_t>(head_size),
        static_cast<std::uint32_t>(block_size), static_cast<std::uint32_t>(max_blocks_per_seq),
        static_cast<std::uint32_t>(num_splits), static_cast<std::uint32_t>(heads_per_task),
        static_cast<std::uint32_t>(tasks_per_block), static_cast<std::uint32_t>(reduce_tasks_per_block),
        static_cast<std::uint32_t>(prologue_vectors_per_block),
        static_cast<std::uint32_t>(prologue_cube_chunk_vectors), static_cast<std::uint32_t>(output_stage),
        static_cast<std::uint32_t>(fused_context_limit), static_cast<float>(scale),
        static_cast<float>(inv_sqrt_len), static_cast<std::uint32_t>(num_blocks),
        static_cast<std::uint32_t>(decode_unpack));
}

void npu_turboquant_build_decode_tiling(at::Tensor& context_lens, at::Tensor& tiling, int64_t num_heads,
                                        int64_t num_kv_heads, int64_t head_size, int64_t block_size,
                                        int64_t max_blocks, int64_t num_splits, int64_t heads_per_task,
                                        int64_t fused_context_limit, int64_t aic_core_count) {
    constexpr const char* op = "npu_turboquant_build_decode_tiling";
    TORCH_CHECK(fused_context_limit >= 0 && fused_context_limit <= INT32_MAX, op,
                ": fused_context_limit must be in [0, INT32_MAX], got ", fused_context_limit);

    TORCH_CHECK(
        context_lens.scalar_type() == at::kInt && context_lens.dim() == 1 && context_lens.is_contiguous(), op,
        ": context_lens must be a contiguous 1-D int32 tensor, got ", context_lens.scalar_type(), " ",
        context_lens.sizes());
    TORCH_CHECK(context_lens.device().is_cpu(), op, ": context_lens must be on the host, got ",
                context_lens.device(),
                ". build_decode_tiling is host C++ and reads these values directly; a device "
                "tensor here would mean a device-to-host copy, which is what this op exists to "
                "stop happening inside the launch.");
    TORCH_CHECK(tiling.scalar_type() == at::kInt && tiling.dim() == 1 && tiling.is_contiguous(), op,
                ": tiling must be a contiguous 1-D int32 buffer, got ", tiling.scalar_type(), " ",
                tiling.sizes());

    const std::int64_t num_tokens = context_lens.size(0);
    TORCH_CHECK(num_tokens > 0, op, ": nothing to describe");
    TORCH_CHECK(num_kv_heads > 0 && num_heads > 0 && num_heads % num_kv_heads == 0, op, ": num_heads (",
                num_heads, ") must be a positive multiple of num_kv_heads (", num_kv_heads, ")");
    TORCH_CHECK(num_splits > 0 && num_splits <= kDecodeMaxSplits, op, ": num_splits must be 1..",
                kDecodeMaxSplits, ", got ", num_splits);
    TORCH_CHECK(block_size > 0 && max_blocks > 0, op, ": block_size and max_blocks must be positive, got ",
                block_size, " and ", max_blocks);
    TORCH_CHECK(max_blocks <= INT64_MAX / block_size, op,
                ": max_blocks * block_size overflows int64: ", max_blocks, " x ", block_size);
    const std::int64_t max_context = max_blocks * block_size;
    const auto* host_lengths = static_cast<const std::int32_t*>(context_lens.data_ptr());
    for (std::int64_t token = 0; token < num_tokens; ++token) {
        TORCH_CHECK(host_lengths[token] >= 0 && host_lengths[token] <= max_context, op, ": context_lens[",
                    token, "] is ", host_lengths[token],
                    "; a decode length must be in [0, max_blocks * block_size] = [0, ", max_context, "]");
    }

    tiling::DecodeTilingRequest request = decode_request(num_tokens, num_heads, num_kv_heads, head_size,
                                                         block_size, max_blocks, num_splits, heads_per_task);
    request.fused_context_limit = static_cast<std::uint32_t>(fused_context_limit);
    const auto plan = tiling::decode_explicit_capacity_plan(
        request, decode_capacity(tiling, aic_core_count, op));
    TORCH_CHECK(plan.valid && plan.launch.tasks > 0, op, ": invalid hardware-aware tiling plan");
    request = plan.request;

    const std::int64_t words =
        static_cast<std::int64_t>(tiling::decode_tiling_words(request.tokens, request.splits, request.grid));
    TORCH_CHECK(tiling.numel() >= words, op, ": tiling holds ", tiling.numel(), " int32 words; ", num_tokens,
                " tokens x ", num_splits, " splits with grid ", request.grid, " needs ", words);

    const bool upload_to_device = !tiling.device().is_cpu();
    const at::Tensor host = at::empty(
        {words}, at::TensorOptions().device(at::kCPU).dtype(at::kInt).pinned_memory(upload_to_device));
    TORCH_CHECK(
        reinterpret_cast<std::uintptr_t>(host.data_ptr()) % alignof(tiling::TurboQuantDecodeTilingData) == 0,
        op, ": the host staging buffer is not ", alignof(tiling::TurboQuantDecodeTilingData),
        "-byte aligned");

    const tiling::DecodeTilingStatus status = tiling::build_decode_tiling(
        request, static_cast<const std::int32_t*>(context_lens.data_ptr()), nullptr, host.data_ptr());
    TORCH_CHECK(status == tiling::DecodeTilingStatus::kOk, op, ": ",
                tiling::decode_tiling_status_text(status));

    tiling.narrow(0, 0, words).copy_(host, upload_to_device);
}

namespace meta {
void npu_turboquant_fused_decode_meta(at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
                                      const std::optional<at::Tensor>&, at::Tensor&, at::Tensor&, at::Tensor&,
                                      at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
                                      at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, double,
                                      double, int64_t, int64_t) {}

void npu_turboquant_build_decode_tiling_meta(at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t,
                                             int64_t, int64_t, int64_t, int64_t, int64_t) {}
}
}

namespace vllm_ascend::turboquant_e8 {

static std::uint32_t serving_u32(std::int64_t value, const char* name) {
    TORCH_CHECK(value > 0 && value <= UINT32_MAX, "E8 ", name, " must fit a positive uint32");
    return static_cast<std::uint32_t>(value);
}

std::int64_t scratch_bytes(std::int64_t tokens, std::int64_t heads, std::int64_t kv_heads,
                            std::int64_t block_size, std::int64_t max_blocks,
                            std::int64_t splits, std::int64_t aic_core_count) {
    const e8_serving::DecodeLaunch launch{
        serving_u32(tokens, "tokens"), serving_u32(heads, "heads"),
        serving_u32(kv_heads, "kv_heads"), serving_u32(block_size, "block_size"), 1,
        serving_u32(max_blocks, "max_blocks"), serving_u32(splits, "splits"),
        serving_u32(aic_core_count, "aic_core_count"), 1.0f};
    TORCH_CHECK(e8_serving::valid_geometry(launch), "invalid E8 serving geometry");
    const auto bytes = e8_serving::scratch_layout(launch).bytes;
    TORCH_CHECK(bytes > 0 && bytes <= INT64_MAX, "E8 scratch exceeds tensor address capacity");
    return static_cast<std::int64_t>(bytes);
}

constexpr std::uint64_t kComponentRows = 16;
static_assert(e8_packet_abi::kRows % kComponentRows == 0);

template <std::size_t N>
static void disjoint_outputs(const at::Tensor* const (&tensors)[N], std::size_t first_output) {
    if (tensors[0]->is_meta()) return;
    for (std::size_t i = first_output; i < N; ++i) {
        const auto begin = reinterpret_cast<std::uintptr_t>(tensors[i]->data_ptr());
        const auto end = begin + tensors[i]->nbytes();
        for (std::size_t j = 0; j < i; ++j) {
            const auto other = reinterpret_cast<std::uintptr_t>(tensors[j]->data_ptr());
            TORCH_CHECK(end <= other || other + tensors[j]->nbytes() <= begin,
                        "E8 outputs/witnesses must not overlap another argument");
        }
    }
}

static void tensor(const at::Tensor& t, at::ScalarType type, std::int64_t elements, const at::Tensor& anchor,
                   const char* name) {
    TORCH_CHECK(t.scalar_type() == type && t.is_contiguous() && t.numel() == elements, name,
                ": unexpected dtype, size or strides");
    TORCH_CHECK(t.device() == anchor.device(), name, ": device differs from query/labels");
    if (!t.is_meta()) {
        TORCH_CHECK(reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 32 == 0, name,
                    ": expected a 32-byte aligned buffer");
    }
}

static void serving_packets(const at::Tensor& key, const at::Tensor& value,
                              const at::Tensor& anchor, std::int64_t block_size) {
    TORCH_CHECK(block_size > 0 && block_size <= UINT32_MAX &&
                    e8_decode::valid_block_size(static_cast<std::uint32_t>(block_size)),
                "E8 block_size must be a power of two in [64, 1024]");
    TORCH_CHECK(key.dim() == 4 && key.size(0) > 0 && key.size(0) <= UINT32_MAX &&
                    key.size(1) == block_size / e8_decode::kRows && key.size(2) > 0 &&
                    key.size(3) == e8_decode::kPacketBytes && value.sizes() == key.sizes(),
                "E8 packet planes must be [blocks, block_size/64, kv_heads, 4352]");
    tensor(key, at::kByte, key.numel(), anchor, "key_packets");
    tensor(value, at::kByte, key.numel(), anchor, "value_packets");
}

static void serving_capacity(const at::Tensor& anchor, std::int64_t cores) {
    serving_u32(cores, "aic_core_count");
    if (!anchor.is_meta()) {
        TORCH_CHECK(anchor.device().is_privateuseone(), "E8 serving requires an NPU tensor");
        TORCH_CHECK(cores == turboquant_bindings::npu_turboquant_aic_capacity(anchor.get_device()),
                    "E8 aic_core_count differs from the available hardware capacity");
    }
}

static void serving_known_equal(const at::Tensor& first, std::int64_t first_dimension,
                                 const at::Tensor& second, std::int64_t second_dimension) {
    const auto left = first.sym_size(first_dimension).maybe_as_int();
    const auto right = second.sym_size(second_dimension).maybe_as_int();
    TORCH_CHECK(!left || !right || *left == *right, "inconsistent symbolic E8 tensor extents");
}

static std::optional<std::int64_t> serving_known_equal_group(
    std::initializer_list<std::pair<const at::Tensor*, std::int64_t>> dimensions) {
    std::optional<std::int64_t> expected;
    for (const auto& dimension : dimensions) {
        const auto concrete = dimension.first->sym_size(dimension.second).maybe_as_int();
        TORCH_CHECK(!expected || !concrete || *expected == *concrete,
                    "inconsistent symbolic E8 tensor extents");
        if (concrete) expected = concrete;
    }
    return expected;
}

static void serving_known_range(const at::Tensor& operand, std::int64_t dimension,
                                 std::int64_t minimum, std::int64_t maximum) {
    const auto concrete = operand.sym_size(dimension).maybe_as_int();
    TORCH_CHECK(!concrete || (*concrete >= minimum && *concrete <= maximum),
                "symbolic E8 tensor extent exceeds serving geometry");
}

static e8_serving::ScatterLaunch validate_scatter(
    const at::Tensor& labels, const at::Tensor& scales, const at::Tensor& slots,
    const at::Tensor& key, const at::Tensor& value, std::int64_t block_size, std::int64_t cores) {
    serving_packets(key, value, labels, block_size);
    serving_capacity(labels, cores);
    TORCH_CHECK(labels.dim() == 4 && labels.size(0) == 2 && labels.size(2) == key.size(2) &&
                    labels.size(3) == e8_packet_abi::kLabelsPerRow && labels.size(1) <= UINT32_MAX,
                "E8 labels must be [2, tokens, kv_heads, 32]");
    TORCH_CHECK(labels.scalar_type() == at::kShort || labels.scalar_type() == at::kUInt16,
                "E8 labels must be int16 or uint16 label bit patterns");
    tensor(labels, labels.scalar_type(), labels.numel(), labels, "labels");
    TORCH_CHECK(scales.dim() == 3 && scales.size(0) == 2 && scales.size(1) == labels.size(1) &&
                    scales.size(2) == key.size(2), "E8 scales must be [2, tokens, kv_heads]");
    tensor(scales, at::kFloat, scales.numel(), labels, "scales");
    TORCH_CHECK(slots.dim() == 1, "E8 slots must be a flat int64 tensor");
    tensor(slots, at::kLong, labels.size(1), labels, "slot_mapping");
    const at::Tensor* const buffers[] = {&labels, &scales, &slots, &key, &value};
    disjoint_outputs(buffers, 3);
    return {static_cast<std::uint32_t>(labels.size(1)), serving_u32(key.size(2), "kv_heads"),
            serving_u32(block_size, "block_size"), serving_u32(key.size(0), "num_blocks"),
            serving_u32(cores, "aic_core_count")};
}

void scatter(at::Tensor& labels, at::Tensor& scales, at::Tensor& slot_mapping,
              at::Tensor& key_packets, at::Tensor& value_packets,
              std::int64_t block_size, std::int64_t aic_core_count) {
    const c10::DeviceGuard device_guard(labels.device());
    const auto launch = validate_scatter(labels, scales, slot_mapping, key_packets, value_packets,
                                         block_size, aic_core_count);
    const e8_serving::ScatterBuffers buffers{labels.data_ptr(), scales.data_ptr(), slot_mapping.data_ptr(),
                                             key_packets.data_ptr(), value_packets.data_ptr()};
    launch_e8_scatter(c10_npu::getCurrentNPUStream(labels.get_device()).stream(), &launch, &buffers);
}

void scatter_meta(at::Tensor& labels, at::Tensor& scales, at::Tensor& slot_mapping,
                   at::Tensor& key_packets, at::Tensor& value_packets,
                   std::int64_t block_size, std::int64_t aic_core_count) {
    const at::Tensor* const operands[] = {&labels, &scales, &slot_mapping, &key_packets, &value_packets};
    if (std::any_of(std::begin(operands), std::end(operands), [](const at::Tensor* operand) {
            return operand->unsafeGetTensorImpl()->has_symbolic_sizes_strides();
        })) {
        TORCH_CHECK(labels.dim() == 4 && scales.dim() == 3 && slot_mapping.dim() == 1 &&
                        key_packets.dim() == 4 && value_packets.dim() == 4,
                    "invalid symbolic E8 scatter tensor ranks");
        TORCH_CHECK((labels.scalar_type() == at::kShort || labels.scalar_type() == at::kUInt16) &&
                        scales.scalar_type() == at::kFloat && slot_mapping.scalar_type() == at::kLong &&
                        key_packets.scalar_type() == at::kByte && value_packets.scalar_type() == at::kByte,
                    "invalid symbolic E8 scatter tensor dtypes");
        TORCH_CHECK(block_size > 0 && block_size <= UINT32_MAX &&
                        e8_decode::valid_block_size(static_cast<std::uint32_t>(block_size)) &&
                        aic_core_count > 0 && aic_core_count <= e8_serving::kMaxAicCores,
                    "invalid symbolic E8 scatter geometry");
        const auto check_dimension = [](const at::Tensor& operand, std::int64_t dimension, std::int64_t expected) {
            const auto concrete = operand.sym_size(dimension).maybe_as_int();
            TORCH_CHECK(!concrete || *concrete == expected, "invalid symbolic E8 scatter static extent");
        };
        check_dimension(labels, 0, 2);
        check_dimension(labels, 3, e8_packet_abi::kLabelsPerRow);
        check_dimension(scales, 0, 2);
        serving_known_range(labels, 1, 0, UINT32_MAX);
        serving_known_range(labels, 2, 1, UINT32_MAX);
        serving_known_equal_group({{&labels, 1}, {&scales, 1}, {&slot_mapping, 0}});
        serving_known_equal_group({{&labels, 2}, {&scales, 2}, {&key_packets, 2}, {&value_packets, 2}});
        serving_known_range(scales, 1, 0, UINT32_MAX);
        serving_known_range(scales, 2, 1, UINT32_MAX);
        serving_known_range(slot_mapping, 0, 0, UINT32_MAX);
        for (const auto* packet : {&key_packets, &value_packets}) {
            serving_known_range(*packet, 0, 1, UINT32_MAX);
            serving_known_range(*packet, 2, 1, UINT32_MAX);
            check_dimension(*packet, 1, block_size / e8_decode::kRows);
            check_dimension(*packet, 3, e8_packet_abi::kPacketBytes);
        }
        for (std::int64_t dimension = 0; dimension < key_packets.dim(); ++dimension)
            serving_known_equal(key_packets, dimension, value_packets, dimension);
        for (const auto* operand : operands)
            TORCH_CHECK(operand->device() == labels.device(), "E8 scatter tensor devices differ");
        return;
    }
    validate_scatter(labels, scales, slot_mapping, key_packets, value_packets, block_size, aic_core_count);
}

static e8_serving::DecodeLaunch validate_serving_decode(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const at::Tensor& tables, const at::Tensor& lengths, const at::Tensor& scratch,
    const at::Tensor& output, std::int64_t block_size, std::int64_t splits,
    std::int64_t cores, double scale) {
    serving_packets(key, value, query, block_size);
    serving_capacity(query, cores);
    TORCH_CHECK(query.dim() == 3 && query.size(2) == e8_decode::kChannels &&
                    output.sizes() == query.sizes(), "E8 query and output must be [tokens, heads, 256]");
    tensor(query, at::kFloat, query.numel(), query, "query");
    tensor(output, at::kBFloat16, query.numel(), query, "output");
    TORCH_CHECK(tables.dim() == 2 && tables.size(0) == query.size(0),
                "E8 block tables must cover the padded decode extent");
    tensor(tables, at::kInt, tables.numel(), query, "block_tables");
    TORCH_CHECK(lengths.dim() == 1, "E8 context lengths must be flat");
    tensor(lengths, at::kInt, query.size(0), query, "context_lens");
    const e8_serving::DecodeLaunch launch{
        serving_u32(query.size(0), "tokens"), serving_u32(query.size(1), "heads"),
        serving_u32(key.size(2), "kv_heads"), serving_u32(block_size, "block_size"),
        serving_u32(key.size(0), "num_blocks"), serving_u32(tables.size(1), "max_blocks"),
        serving_u32(splits, "splits"), serving_u32(cores, "aic_core_count"), static_cast<float>(scale)};
    TORCH_CHECK(e8_serving::valid_geometry(launch), "invalid E8 serving decode geometry");
    TORCH_CHECK(scratch.dim() == 1 &&
                    static_cast<std::uint64_t>(scratch.numel()) >= e8_serving::scratch_layout(launch).bytes,
                "E8 serving scratch is too small for the capacity plan");
    tensor(scratch, at::kByte, scratch.numel(), query, "scratch");
    const at::Tensor* const buffers[] = {&query, &key, &value, &tables, &lengths, &scratch, &output};
    disjoint_outputs(buffers, 5);
    return launch;
}

void decode(at::Tensor& query, at::Tensor& key_packets, at::Tensor& value_packets,
             at::Tensor& block_tables, at::Tensor& context_lens, at::Tensor& scratch, at::Tensor& output,
             std::int64_t block_size, std::int64_t splits, std::int64_t aic_core_count, double scale) {
    const c10::DeviceGuard device_guard(query.device());
    const auto launch = validate_serving_decode(query, key_packets, value_packets, block_tables,
                                                context_lens, scratch, output, block_size, splits,
                                                aic_core_count, scale);
    const e8_serving::DecodeBuffers buffers{query.data_ptr(), key_packets.data_ptr(), value_packets.data_ptr(),
                                            block_tables.data_ptr(), context_lens.data_ptr(), scratch.data_ptr(),
                                            output.data_ptr()};
    launch_e8_serving_decode(c10_npu::getCurrentNPUStream(query.get_device()).stream(), &launch, &buffers);
}

void decode_meta(at::Tensor& query, at::Tensor& key_packets, at::Tensor& value_packets,
                  at::Tensor& block_tables, at::Tensor& context_lens, at::Tensor& scratch, at::Tensor& output,
                  std::int64_t block_size, std::int64_t splits, std::int64_t aic_core_count, double scale) {
    const at::Tensor* const operands[] = {&query, &key_packets, &value_packets, &block_tables,
                                         &context_lens, &scratch, &output};
    if (std::any_of(std::begin(operands), std::end(operands), [](const at::Tensor* operand) {
            return operand->unsafeGetTensorImpl()->has_symbolic_sizes_strides();
        })) {
        TORCH_CHECK(query.dim() == 3 && output.dim() == 3 && key_packets.dim() == 4 && value_packets.dim() == 4 &&
                        block_tables.dim() == 2 && context_lens.dim() == 1 && scratch.dim() == 1,
                    "invalid symbolic E8 decode tensor ranks");
        TORCH_CHECK(query.scalar_type() == at::kFloat && output.scalar_type() == at::kBFloat16 &&
                        key_packets.scalar_type() == at::kByte && value_packets.scalar_type() == at::kByte &&
                        block_tables.scalar_type() == at::kInt && context_lens.scalar_type() == at::kInt &&
                        scratch.scalar_type() == at::kByte, "invalid symbolic E8 decode tensor dtypes");
        TORCH_CHECK(block_size > 0 && block_size <= UINT32_MAX &&
                        e8_decode::valid_block_size(static_cast<std::uint32_t>(block_size)) &&
                        aic_core_count > 0 && aic_core_count <= e8_serving::kMaxAicCores &&
                        splits > 0 && splits <= aic_core_count && std::isfinite(static_cast<float>(scale)) && scale > 0,
                    "invalid symbolic E8 decode geometry");
        const auto check_dimension = [](const at::Tensor& operand, std::int64_t dimension, std::int64_t expected) {
            const auto concrete = operand.sym_size(dimension).maybe_as_int();
            TORCH_CHECK(!concrete || *concrete == expected, "invalid symbolic E8 decode static extent");
        };
        check_dimension(query, 2, e8_decode::kChannels);
        check_dimension(output, 2, e8_decode::kChannels);
        const auto tokens = serving_known_equal_group(
            {{&query, 0}, {&output, 0}, {&block_tables, 0}, {&context_lens, 0}});
        const auto heads = serving_known_equal_group({{&query, 1}, {&output, 1}});
        for (const auto* extent : {&query, &output}) {
            serving_known_range(*extent, 0, 1, UINT32_MAX);
            serving_known_range(*extent, 1, 1, UINT32_MAX);
        }
        serving_known_range(block_tables, 0, 1, UINT32_MAX);
        serving_known_range(block_tables, 1, 1, INT32_MAX / block_size);
        serving_known_range(context_lens, 0, 1, UINT32_MAX);
        for (const auto* packet : {&key_packets, &value_packets}) {
            serving_known_range(*packet, 0, 1, UINT32_MAX);
            serving_known_range(*packet, 2, 1, UINT32_MAX);
            check_dimension(*packet, 1, block_size / e8_decode::kRows);
            check_dimension(*packet, 3, e8_packet_abi::kPacketBytes);
        }
        for (std::int64_t dimension = 0; dimension < key_packets.dim(); ++dimension)
            serving_known_equal(key_packets, dimension, value_packets, dimension);
        const auto kv_heads = serving_known_equal_group({{&key_packets, 2}, {&value_packets, 2}});
        const auto blocks = serving_known_equal_group({{&key_packets, 0}, {&value_packets, 0}});
        const auto max_blocks = block_tables.sym_size(1).maybe_as_int();
        TORCH_CHECK(!heads || !kv_heads || *heads % *kv_heads == 0,
                    "symbolic E8 query heads must be a multiple of KV heads");
        if (tokens && kv_heads) {
            TORCH_CHECK(splits <= e8_serving::split_capacity(static_cast<std::uint32_t>(*tokens),
                                                            static_cast<std::uint32_t>(*kv_heads),
                                                            static_cast<std::uint32_t>(aic_core_count)),
                        "symbolic E8 splits exceed available AIC capacity");
        }
        if (tokens && heads && kv_heads && blocks && max_blocks) {
            const e8_serving::DecodeLaunch launch{
                static_cast<std::uint32_t>(*tokens), static_cast<std::uint32_t>(*heads),
                static_cast<std::uint32_t>(*kv_heads), static_cast<std::uint32_t>(block_size),
                static_cast<std::uint32_t>(*blocks), static_cast<std::uint32_t>(*max_blocks),
                static_cast<std::uint32_t>(splits), static_cast<std::uint32_t>(aic_core_count),
                static_cast<float>(scale)};
            TORCH_CHECK(e8_serving::valid_geometry(launch), "invalid symbolic E8 serving geometry");
            const auto scratch_size = scratch.sym_size(0).maybe_as_int();
            TORCH_CHECK(!scratch_size ||
                            static_cast<std::uint64_t>(*scratch_size) >= e8_serving::scratch_layout(launch).bytes,
                        "symbolic E8 serving scratch is too small for the capacity plan");
        }
        for (const auto* operand : operands)
            TORCH_CHECK(operand->device() == query.device(), "E8 decode tensor devices differ");
        return;
    }
    validate_serving_decode(query, key_packets, value_packets, block_tables, context_lens, scratch,
                            output, block_size, splits, aic_core_count, scale);
}

static void decode_stats_impl(at::Tensor& query, at::Tensor& key, at::Tensor& value,
                              at::Tensor& tables, at::Tensor& lengths, at::Tensor& scratch,
                              at::Tensor& output, at::Tensor& stats, std::int64_t block_size,
                              std::int64_t splits, std::int64_t cores, double scale, bool meta) {
    const auto launch = validate_serving_decode(query, key, value, tables, lengths, scratch, output,
                                                block_size, splits, cores, scale);
    TORCH_CHECK(stats.dim() == 3 && stats.size(0) == query.size(0) && stats.size(1) == query.size(1) &&
                    stats.size(2) == 2, "E8 stats must be [tokens, heads, 2]");
    tensor(stats, at::kFloat, stats.numel(), query, "stats");
    TORCH_CHECK(static_cast<std::uint64_t>(scratch.numel()) >=
                    e8_serving::stats_scratch_bytes(e8_serving::scratch_layout(launch)),
                "E8 scratch does not cover the padded softmax statistics");
    const at::Tensor* const operands[] = {&query, &key, &value, &tables, &lengths, &scratch, &output, &stats};
    disjoint_outputs(operands, 7);
    if (meta) return;
    const e8_serving::DecodeBuffers buffers{query.data_ptr(), key.data_ptr(), value.data_ptr(),
                                            tables.data_ptr(), lengths.data_ptr(), scratch.data_ptr(),
                                            output.data_ptr()};
    launch_e8_serving_decode_stats(c10_npu::getCurrentNPUStream(query.get_device()).stream(),
                                   &launch, &buffers, stats.data_ptr());
}

void decode_with_stats(at::Tensor& query, at::Tensor& key, at::Tensor& value, at::Tensor& tables,
                       at::Tensor& lengths, at::Tensor& scratch, at::Tensor& output, at::Tensor& stats,
                       std::int64_t block_size, std::int64_t splits, std::int64_t cores, double scale) {
    const c10::DeviceGuard device_guard(query.device());
    decode_stats_impl(query, key, value, tables, lengths, scratch, output, stats, block_size, splits, cores, scale, false);
}

void decode_with_stats_meta(at::Tensor& query, at::Tensor& key, at::Tensor& value, at::Tensor& tables,
                            at::Tensor& lengths, at::Tensor& scratch, at::Tensor& output, at::Tensor& stats,
                            std::int64_t block_size, std::int64_t splits, std::int64_t cores, double scale) {
    decode_stats_impl(query, key, value, tables, lengths, scratch, output, stats, block_size, splits, cores, scale, true);
}

static void validate_reader(const at::Tensor& query, const at::Tensor& key_packets,
                            const at::Tensor& value_packets, const at::Tensor& packet_offsets,
                            const at::Tensor& output, const at::Tensor& key_witness,
                            const at::Tensor& value_witness, const at::Tensor& score_witness,
                            std::int64_t tiles, std::int64_t last_rows, double scale) {
    constexpr std::int64_t kReaderMaxTiles = 256;
    TORCH_CHECK(tiles >= 4 && tiles <= kReaderMaxTiles && tiles % 2 == 0,
                "E8 reader requires an even tile count in [4, 256]");
    TORCH_CHECK(last_rows > 0 && last_rows <= e8_decode::kRows && std::isfinite(static_cast<float>(scale)),
                "invalid E8 live rows or attention scale");
    TORCH_CHECK(query.dim() == 2 && query.size(0) == 16 && query.size(1) == 256,
                "E8 query must be cache-basis FP32 [16, 256], rows 6..15 zero");
    tensor(query, at::kFloat, 16 * 256, query, "query");
    TORCH_CHECK(key_packets.dim() == 2 && value_packets.sizes() == key_packets.sizes() &&
                    key_packets.size(0) > 0 && key_packets.size(1) == e8_packet_abi::kPacketBytes,
                "E8 planes must be UINT8 [packets, 4352], with embedded FP32 scales");
    tensor(key_packets, at::kByte, key_packets.numel(), query, "key_packets");
    tensor(value_packets, at::kByte, key_packets.numel(), query, "value_packets");

    TORCH_CHECK(packet_offsets.dim() == 1, "E8 offsets must be a flat INT64 byte-offset table");

    tensor(packet_offsets, at::kLong, ((tiles + 3) / 4) * 4, query, "packet_offsets");
    tensor(output, at::kBFloat16, 6 * 256, query, "output");
    tensor(key_witness, at::kBFloat16, tiles * 64 * 256, query, "key_witness");
    tensor(value_witness, at::kBFloat16, tiles * 64 * 256, query, "value_witness");
    tensor(score_witness, at::kFloat, tiles * 6 * 64, query, "score_witness");
    const at::Tensor* const buffers[] = {&query,  &key_packets, &value_packets, &packet_offsets,
                                         &output, &key_witness, &value_witness, &score_witness};
    disjoint_outputs(buffers, 4);
}

void reader(at::Tensor& query, at::Tensor& key_packets, at::Tensor& value_packets, at::Tensor& packet_offsets,
            at::Tensor& output, at::Tensor& key_witness, at::Tensor& value_witness, at::Tensor& score_witness,
            std::int64_t tiles, std::int64_t last_rows, double scale) {
    validate_reader(query, key_packets, value_packets, packet_offsets, output, key_witness, value_witness,
                    score_witness, tiles, last_rows, scale);
    const e8_decode::Launch launch{static_cast<std::uint32_t>(tiles), static_cast<std::uint32_t>(last_rows),
                                   static_cast<float>(scale)};
    const e8_decode::Buffers buffers{key_packets.data_ptr(),    value_packets.data_ptr(),
                                     packet_offsets.data_ptr(), query.data_ptr(),
                                     output.data_ptr(),         key_witness.data_ptr(),
                                     value_witness.data_ptr(),  score_witness.data_ptr()};
    launch_e8_fused_decode_fp32(c10_npu::getCurrentNPUStream().stream(), &launch, &buffers);
}

void reader_meta(at::Tensor& query, at::Tensor& key_packets, at::Tensor& value_packets,
                 at::Tensor& packet_offsets, at::Tensor& output, at::Tensor& key_witness,
                 at::Tensor& value_witness, at::Tensor& score_witness, std::int64_t tiles,
                 std::int64_t last_rows, double scale) {
    validate_reader(query, key_packets, value_packets, packet_offsets, output, key_witness, value_witness,
                    score_witness, tiles, last_rows, scale);
}

static void validate_dequant(const at::Tensor& labels, const at::Tensor& scales, const at::Tensor& bf16,
                             const at::Tensor& int8) {
    tensor(labels, at::kUInt16, 512, labels, "labels");
    tensor(scales, at::kFloat, kComponentRows, labels, "scales");
    tensor(bf16, at::kBFloat16, 4096, labels, "bf16");
    tensor(int8, at::kChar, 4096, labels, "int8");
    const at::Tensor* const buffers[] = {&labels, &scales, &bf16, &int8};
    disjoint_outputs(buffers, 2);
}

void dequant(at::Tensor& labels, at::Tensor& scales, at::Tensor& bf16, at::Tensor& int8) {
    validate_dequant(labels, scales, bf16, int8);
    launch_e8_parallel_component(
        c10_npu::getCurrentNPUStream().stream(), static_cast<std::uint16_t*>(labels.data_ptr()),
        static_cast<float*>(scales.data_ptr()), static_cast<std::uint16_t*>(bf16.data_ptr()),
        static_cast<std::int8_t*>(int8.data_ptr()));
}

void dequant_meta(at::Tensor& labels, at::Tensor& scales, at::Tensor& bf16, at::Tensor& int8) {
    validate_dequant(labels, scales, bf16, int8);
}

static void validate_dequant_packet(const at::Tensor& packets, const at::Tensor& bf16, const at::Tensor& int8) {
    TORCH_CHECK(packets.dim() == 2 && packets.size(0) > 0 && packets.size(1) == e8_packet_abi::kPacketBytes,
                "E8 packets must be UINT8 [packets, 4352], with embedded FP32 scales");
    TORCH_CHECK(bf16.dim() == 3 && bf16.size(0) == packets.size(0) && bf16.size(1) == e8_packet_abi::kRows &&
                    bf16.size(2) == e8_packet_abi::kChannels && int8.sizes() == bf16.sizes(),
                "E8 packet dequantization outputs must both have shape [packets, 64, 256]");
    tensor(packets, at::kByte, packets.numel(), packets, "packets");
    tensor(bf16, at::kBFloat16, bf16.numel(), packets, "bf16");
    tensor(int8, at::kChar, bf16.numel(), packets, "int8");
    const at::Tensor* const buffers[] = {&packets, &bf16, &int8};
    disjoint_outputs(buffers, 1);
}

void dequant_packet(at::Tensor& packets, at::Tensor& bf16, at::Tensor& int8) {
    validate_dequant_packet(packets, bf16, int8);
    auto* stream = c10_npu::getCurrentNPUStream().stream();
    auto* packet_bytes = static_cast<std::uint8_t*>(packets.data_ptr());
    auto* bf16_rows = static_cast<std::uint16_t*>(bf16.data_ptr());
    auto* int8_rows = static_cast<std::int8_t*>(int8.data_ptr());
    const auto packet_count = static_cast<std::uint64_t>(packets.size(0));
    for (std::uint64_t i = 0; i < packet_count; ++i) {
        auto* packet = packet_bytes + i * e8_packet_abi::kPacketBytes;
        for (std::uint64_t row = 0; row < e8_packet_abi::kRows; row += kComponentRows) {
            auto* labels = reinterpret_cast<std::uint16_t*>(packet + row * e8_packet_abi::kLabelRowBytes);
            auto* scales = reinterpret_cast<float*>(packet + e8_packet_abi::kScaleOffset + row * sizeof(float));
            const std::uint64_t output = (i * e8_packet_abi::kRows + row) * e8_packet_abi::kChannels;
            launch_e8_parallel_component(stream, labels, scales, bf16_rows + output, int8_rows + output);
        }
    }
}

void dequant_packet_meta(at::Tensor& packets, at::Tensor& bf16, at::Tensor& int8) {
    validate_dequant_packet(packets, bf16, int8);
}
}
