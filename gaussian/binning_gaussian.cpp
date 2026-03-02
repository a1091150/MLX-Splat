#include "binning_gaussian.h"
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

std::vector<mx::array> binning_gaussian_test(
    struct BinningGaussianInputParameter bgip) {
  auto prim = std::make_shared<BinningGaussian>(to_stream(bgip.s), bgip.bgp);

  const int num_intersects = bgip.bgp.num_intersects;

  auto output_shapes = std::vector<mx::Shape>{
      {num_intersects},
      {num_intersects},
  };

  auto output_type = std::vector<mx::Dtype>{
      mx::int32,
      mx::int64,
  };

  std::vector<mx::array> inputs = {
      mx::contiguous(bgip.xys),
      mx::contiguous(bgip.depth),
      mx::contiguous(bgip.radii),
      mx::contiguous(bgip.cum_tiles_hit),
  };
  
  auto ret = mx::array::make_arrays(output_shapes, output_type, prim, inputs);
  return ret;
}

#ifdef _METAL_
void BinningGaussian::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
    std::memset(o.data<void>(), 0, o.nbytes());
  }

  auto& xys = inputs[0];
  auto& depth = inputs[1];
  auto& radii = inputs[2];
  auto& cum_tiles_hit = inputs[3];
  auto tile_bounds = mx::array(
      {
          std::get<0>(bgp.tile_bounds),
          std::get<1>(bgp.tile_bounds),
          std::get<2>(bgp.tile_bounds),
      },
      mx::uint32);

  auto& gaussian_ids_unsorted = outputs[0];
  auto& isect_ids_unsorted = outputs[1];

  const int N = xys.shape(0);
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  // map_gaussian_to_intersects_kernel

  std::string kname = "map_gaussian_to_intersects_kernel";
  auto lib = d.get_library("mlx_ext", current_binary_dir());
  auto kernel = d.get_kernel(kname, lib);
  auto& compute_encoder = d.get_command_encoder(s.index);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_bytes(N, 0);
  compute_encoder.set_input_array(xys, 1);
  compute_encoder.set_input_array(depth, 2);
  compute_encoder.set_input_array(radii, 3);
  compute_encoder.set_input_array(cum_tiles_hit, 4);
  compute_encoder.set_input_array(tile_bounds, 5);
  compute_encoder.set_output_array(isect_ids_unsorted, 6);
  compute_encoder.set_output_array(gaussian_ids_unsorted, 7);

  const int maxThread = kernel->maxTotalThreadsPerThreadgroup();
  size_t tgp_size = std::min(N, maxThread);
  MTL::Size thread_group_size = MTL::Size(tgp_size, 1, 1);
  MTL::Size grid_size = MTL::Size(N, 1, 1);
  compute_encoder.dispatch_threads(grid_size, thread_group_size);
}
#else
void BinningGaussian::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& out) {
  throw std::runtime_error("No GPU implementation.");
}
#endif

std::vector<mx::array> BinningGaussian::jvp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& tangents,
    const std::vector<int>& argnums) {
  throw std::runtime_error("BinningGaussian Not Supported jvp");
}

/** The vector-Jacobian product. */
std::vector<mx::array> BinningGaussian::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>&) {
  throw std::runtime_error("BinningGaussian Not Supported vjp");
}

void BinningGaussian::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  // Do nothing
}

std::pair<std::vector<mx::array>, std::vector<int>> BinningGaussian::vmap(
    const std::vector<mx::array>& inputs,
    const std::vector<int>& axes) {
  throw std::runtime_error("No vmap implementation.");
}

bool BinningGaussian::is_equivalent(const Primitive& other) const {
  return false;
}
} // namespace my_ext
