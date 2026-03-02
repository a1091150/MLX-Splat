#include "spherical_harmonics_backward.h"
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

std::vector<mx::array> spherical_harmonics_backward(
    struct SphericalHarmonicsBackwardInputParameter shbip) {
  auto prim = std::make_shared<SphericalHarmonicsBackward>(
      to_stream(shbip.s), shbip.shbp);

  unsigned num_bases = num_sh_bases(shbip.shbp.degree);
  auto output_shapes =
      std::vector<mx::Shape>{{(int)shbip.shbp.num_points, (int)num_bases, 3}};

  auto output_type = std::vector<mx::Dtype>{
      mx::float32,
  };

  std::vector<mx::array> inputs = {
      mx::contiguous(shbip.view_direction),
      mx::contiguous(shbip.v_rgbs),
  };

  std::vector<std::string> vv = {
      "view_direction",
      "v_rgbs",
  };

  check_is_nan(vv, inputs);
  auto ret = mx::array::make_arrays(output_shapes, output_type, prim, inputs);
  std::vector<std::string> v2 = {"v_coefficient"};
  check_is_nan(v2, ret);
  return ret;
}

#ifdef _METAL_
void SphericalHarmonicsBackward::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }

  auto& view_direction = inputs[0];
  auto& v_rgbs = inputs[1];
  auto& v_coefficient = outputs[0];

  const unsigned N = shbp.num_points;
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  std::string kname = "compute_sh_backward_kernel";
  auto lib = d.get_library("mlx_ext", current_binary_dir());
  auto kernel = d.get_kernel(kname, lib);
  auto& compute_encoder = d.get_command_encoder(s.index);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_bytes(N, 0);
  compute_encoder.set_bytes(shbp.degree, 1);
  compute_encoder.set_bytes(shbp.degrees_to_use, 2);
  compute_encoder.set_input_array(view_direction, 3);
  compute_encoder.set_input_array(v_rgbs, 4);
  compute_encoder.set_output_array(v_coefficient, 5);

  const unsigned maxThread = kernel->maxTotalThreadsPerThreadgroup();
  size_t tgp_size = std::min(N, maxThread);
  MTL::Size thread_group_size = MTL::Size(tgp_size, 1, 1);
  MTL::Size grid_size = MTL::Size(N, 1, 1);
  compute_encoder.dispatch_threads(grid_size, thread_group_size);
}
#else
void SphericalHarmonicsBackward::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& out) {
  throw std::runtime_error("BinningTile has no GPU implementation.");
}
#endif

std::vector<mx::array> SphericalHarmonicsBackward::jvp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& tangents,
    const std::vector<int>& argnums) {
  throw std::runtime_error("Not Supported");
}

/** The vector-Jacobian product. */
std::vector<mx::array> SphericalHarmonicsBackward::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>&) {
  throw std::runtime_error("Not Supported");
}

void SphericalHarmonicsBackward::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  // Do nothing
}

std::pair<std::vector<mx::array>, std::vector<int>>
SphericalHarmonicsBackward::vmap(
    const std::vector<mx::array>& inputs,
    const std::vector<int>& axes) {
  throw std::runtime_error("No vmap implementation.");
}

bool SphericalHarmonicsBackward::is_equivalent(const Primitive& other) const {
  return false;
}
} // namespace my_ext