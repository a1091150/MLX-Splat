#include "spherical_harmonics.h"
#include <iostream>
#include "../gaussian_backward/spherical_harmonics_backward.h"
#include "../helper/helper.h"
#include "mlx/backend/common/utils.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/utils.h"

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif

namespace my_ext {

std::vector<mx::array> spherical_harmonics_forward(
    struct SphericalHarmonicsInputParameter ship) {
  auto prim = std::make_shared<SphericalHarmonics>(to_stream(ship.s), ship.shp);
  auto output_shapes = std::vector<mx::Shape>{{(int)ship.shp.num_points, 3}};

  auto output_type = std::vector<mx::Dtype>{
      mx::float32,
  };

  std::vector<mx::array> inputs = {
      mx::contiguous(ship.view_direction),
      mx::contiguous(ship.coefficient),
  };

  std::vector<std::string> vv = {
      "view_direction",
      "coefficient",
  };

  check_is_nan(vv, inputs);
  auto ret = mx::array::make_arrays(output_shapes, output_type, prim, inputs);
  check_is_nan({"rgbs"}, ret);
  return ret;
}

#ifdef _METAL_
void SphericalHarmonics::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
    std::memset(o.data<void>(), 0, o.nbytes());
  }

  auto& view_direction = inputs[0];
  auto& coefficient = inputs[1];

  auto& rgbs = outputs[0];

  const unsigned N = shp.num_points;

  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  std::string kname = "compute_sh_forward_kernel";
  auto lib = d.get_library("mlx_ext", current_binary_dir());
  auto kernel = d.get_kernel(kname, lib);
  auto& compute_encoder = d.get_command_encoder(s.index);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_bytes(N, 0);
  compute_encoder.set_bytes(shp.degree, 1);
  compute_encoder.set_bytes(shp.degrees_to_use, 2);
  compute_encoder.set_input_array(view_direction, 3);
  compute_encoder.set_input_array(coefficient, 4);
  compute_encoder.set_output_array(rgbs, 5);

  const unsigned maxThread = kernel->maxTotalThreadsPerThreadgroup();
  size_t tgp_size = std::min(N, maxThread);
  MTL::Size thread_group_size = MTL::Size(tgp_size, 1, 1);
  MTL::Size grid_size = MTL::Size(N, 1, 1);
  compute_encoder.dispatch_threads(grid_size, thread_group_size);
}
#else
void SphericalHarmonics::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& out) {
  throw std::runtime_error("BinningTile has no GPU implementation.");
}
#endif

/** The vector-Jacobian product. */
std::vector<mx::array> SphericalHarmonics::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>&) {
  auto v_rgbs = cotangents[0];
  auto& view_direction = primals[0];
  // auto& coefficient = primals[1];

  struct my_ext::SphericalHarmonicsBackwardParameter shbp = {
      .num_points = shp.num_points,
      .degree = shp.degree,
      .degrees_to_use = shp.degrees_to_use,
  };

  struct my_ext::SphericalHarmonicsBackwardInputParameter shbip = {
      .view_direction = view_direction,
      .v_rgbs = v_rgbs,
      .s = stream(),
      .shbp = shbp,
  };

  auto ret = my_ext::spherical_harmonics_backward(shbip);
  auto& v_coefficient = ret[0];

  std::vector<mx::array> vjps;
  for (int a : argnums) {
    switch (a) {
      case 0:
        vjps.push_back(mx::zeros_like(primals[a]));
        break;
      case 1:
        vjps.push_back(v_coefficient);
        break;
      default:
        break;
    }
  }

  return vjps;
} // namespace my_ext

std::vector<mx::array> SphericalHarmonics::jvp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& tangents,
    const std::vector<int>& argnums) {
  throw std::runtime_error("Not Supported");
}

void SphericalHarmonics::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  // Do nothing
}

std::pair<std::vector<mx::array>, std::vector<int>> SphericalHarmonics::vmap(
    const std::vector<mx::array>& inputs,
    const std::vector<int>& axes) {
  throw std::runtime_error("No vmap implementation.");
}

bool SphericalHarmonics::is_equivalent(const Primitive& other) const {
  return false;
}
} // namespace my_ext