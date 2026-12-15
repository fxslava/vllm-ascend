#include "csrc/attention/turboquant/common/e8_serving.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void geometry() {
  for (const auto cores : {28u, 32u})
    for (const auto batch : {1u, 4u}) {
      const auto maximum_splits = cores / (batch * 4);
      require(e8_serving::split_capacity(batch, 4, cores) == maximum_splits,
              "single-wave split capacity differs from hardware budget");
      for (unsigned splits = 1; splits <= maximum_splits; ++splits)
        for (const auto heads : {4u, 16u, 24u, 32u})
          for (const auto block : {64u, 128u, 256u}) {
            const e8_serving::DecodeLaunch launch{batch,       heads,  4,     block,  batch * 4 + 1,
                                                  256 / block, splits, cores, 0.0625f};
            require(e8_serving::valid_geometry(launch), "supported short geometry refused");
            const auto layout = e8_serving::scratch_layout(launch);
            const auto lanes = std::uint64_t{batch} * 4;
            const auto groups = (heads / 4 + 5) / 6;
            const auto tiles = ((launch.max_blocks + splits - 1) / splits) * (block / 64);
            require(layout.lanes == lanes && layout.groups == groups && layout.tiles == tiles,
                    "scratch metadata geometry differs");
            require(layout.tasks == 0 && layout.offsets == lanes * splits * sizeof(e8_decode::Task),
                    "scratch task table size differs");
            require(layout.offset_stride == (tiles + 3) / 4 * 4 && layout.offset_stride >= tiles,
                    "offset map does not pad complete DMA bursts");
            require(layout.query == layout.offsets + lanes * splits * layout.offset_stride * 8,
                    "scratch packet offset map size differs");
            require(layout.output == layout.query + lanes * groups * 16 * 256 * 4, "scratch padded query size differs");
            require(layout.workspace == layout.output + lanes * groups * 6 * 256 * 2,
                    "scratch padded output size differs");
            require(e8_serving::stats_scratch_bytes(layout) == layout.bytes + lanes * groups * 6 * 64,
                    "padded stats must follow the unchanged serving scratch");
            const auto partials = splits == 1 ? 0 : lanes * groups * 6 * splits * 272 * 4;
            require(layout.bytes == layout.workspace + partials, "split workspace size differs");
            for (const auto offset :
                 {layout.tasks, layout.offsets, layout.query, layout.output, layout.workspace, layout.bytes})
              require(offset % 32 == 0, "scratch section is not DMA aligned");
          }
    }
  const e8_serving::DecodeLaunch capture{32, 24, 4, 64, 129, 4, 1, 28, 0.0625f};
  require(e8_serving::valid_geometry(capture), "padded unsplit capture batch refused");
  require(e8_decode::launch_grid(32 * 4, 28) == 28, "padded physical launch exceeds AIC capacity");
  require(e8_decode::launch_grid(16, 28) == 16, "small physical launch geometry differs");
}

void failures() {
  const e8_serving::DecodeLaunch valid{1, 24, 4, 64, 5, 4, 1, 28, 0.0625f};
  for (unsigned field = 0; field < 11; ++field) {
    auto launch = valid;
    switch (field) {
      case 0:
        launch.tokens = 0;
        break;
      case 1:
        launch.heads = 0;
        break;
      case 2:
        launch.kv_heads = 0;
        break;
      case 3:
        launch.heads = 23;
        break;
      case 4:
        launch.block_size = 192;
        break;
      case 5:
        launch.num_blocks = 0;
        break;
      case 6:
        launch.max_blocks = 0;
        break;
      case 7:
        launch.splits = 0;
        break;
      case 8:
        launch.splits = 8;
        break;
      case 9:
        launch.aic_core_count = 0;
        break;
      default:
        launch.max_blocks = UINT32_MAX;
        break;
    }
    require(!e8_serving::valid_geometry(launch) && !e8_serving::scratch_layout(launch).bytes,
            "invalid E8 geometry accepted");
  }
  for (const auto scale :
       {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    auto launch = valid;
    launch.attention_scale = scale;
    require(!e8_serving::valid_geometry(launch), "nonpositive or nonfinite attention scale accepted");
  }
  auto overflow = valid;
  overflow.tokens = UINT32_MAX;
  require(!e8_serving::valid_geometry(overflow), "task index overflow accepted");
  overflow = {1, UINT32_MAX, 1, 64, 1, 1, UINT32_MAX, UINT32_MAX, 0.0625f};
  require(!e8_serving::valid_geometry(overflow) || !e8_serving::scratch_layout(overflow).bytes,
          "workspace byte overflow accepted");
  auto wide = valid;
  wide.heads = UINT32_MAX;
  wide.kv_heads = 1;
  const auto layout = e8_serving::scratch_layout(wide);
  require(!e8_serving::valid_geometry(wide) || layout.groups == (std::uint64_t{UINT32_MAX} + 5) / 6,
          "query group ceil division wraps at UINT32_MAX");
}
}  // namespace

int main() try {
  geometry();
  failures();
  std::puts(
      "PASS E8 serving short geometry C28/C32 B1/B4, aligned scratch, split workspace, padded capture and "
      "malformed/overflow guards; CPU only");
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
