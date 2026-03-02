#include "binning_tile.h"
#include <iostream>
#include "../helper/helper.h"

#include "mlx/backend/common/utils.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/utils.h"

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif

namespace my_ext {

std::vector<mx::array> binning_tile_test(
    struct BinningTileInputParameter btip) {
  auto prim = std::make_shared<BinningTile>(to_stream(btip.s), btip.btp);
  const int num_intersects = btip.btp.num_intersects;

  auto output_shapes = std::vector<mx::Shape>{
      {num_intersects, 2},
  };

  auto output_type = std::vector<mx::Dtype>{
      mx::int32,
  };

  std::vector<mx::array> inputs = {
      mx::contiguous(btip.isect_ids_sorted),
  };

  auto ret = mx::array::make_arrays(output_shapes, output_type, prim, inputs);
  return ret;
}

#ifdef _METAL_
void BinningTile::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }

  auto& isect_ids_sorted = inputs[0];
  auto& tile_bins = outputs[0];

  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  std::string kname = "get_tile_bin_edges_kernel";
  auto lib = d.get_library("mlx_ext", current_binary_dir());
  auto kernel = d.get_kernel(kname, lib);
  auto& compute_encoder = d.get_command_encoder(s.index);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_bytes(btp.num_intersects, 0);
  compute_encoder.set_input_array(isect_ids_sorted, 1);
  compute_encoder.set_output_array(tile_bins, 2);

  const int maxThread = kernel->maxTotalThreadsPerThreadgroup();
  size_t tgp_size = std::min(btp.num_intersects, maxThread);
  MTL::Size thread_group_size = MTL::Size(tgp_size, 1, 1);
  MTL::Size grid_size = MTL::Size(btp.num_intersects, 1, 1);
  compute_encoder.dispatch_threads(grid_size, thread_group_size);
}
#else
void BinningTile::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& out) {
  throw std::runtime_error("BinningTile has no GPU implementation.");
}
#endif

std::vector<mx::array> BinningTile::jvp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& tangents,
    const std::vector<int>& argnums) {
  throw std::runtime_error("BinningTile Not Supported jvp");
}

/** The vector-Jacobian product. */
std::vector<mx::array> BinningTile::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>&) {
  throw std::runtime_error("BinningTile Not Supported vjp");
}

void BinningTile::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  // Do nothing
}

std::pair<std::vector<mx::array>, std::vector<int>> BinningTile::vmap(
    const std::vector<mx::array>& inputs,
    const std::vector<int>& axes) {
  throw std::runtime_error("No vmap implementation.");
}

bool BinningTile::is_equivalent(const Primitive& other) const {
  return false;
}
} // namespace my_ext