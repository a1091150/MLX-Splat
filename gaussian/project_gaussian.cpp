#include "project_gaussian.h"
#include <iostream>
#include "../gaussian_backward/project_gaussian_backward.h"
#include "../helper/helper.h"

#include "mlx/backend/common/utils.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/utils.h"

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif

namespace my_ext {

std::vector<mx::array> gaussian_test(
    struct ProjectGaussianInputParameter pgip) {
  auto prim = std::make_shared<ProjectGaussian>(to_stream(pgip.s), pgip.pgp);

  auto& means3d = pgip.means3d;
  const int N = means3d.shape(0);

  auto output_shapes = std::vector<mx::Shape>{
      {N, 6},
      {N, 2},
      {N},
      {N},
      {N, 3},
      {N},
  };

  auto output_type = std::vector<mx::Dtype>{
      mx::float32,
      mx::float32,
      mx::float32,
      mx::int32,
      mx::float32,
      mx::int32,
  };

  std::vector<mx::array> inputs = {
      mx::contiguous(pgip.means3d),
      mx::contiguous(pgip.scales),
      mx::contiguous(pgip.quats),
      mx::contiguous(pgip.viewmat),
      mx::contiguous(pgip.projmat),
  };

  std::vector<std::string> vv = {
      "means3d",
      "scales",
      "quats",
      "viewmat",
      "projmat",
  };

  check_is_nan(vv, inputs);
  save_to_npy(vv, inputs);
  auto ret = mx::array::make_arrays(output_shapes, output_type, prim, inputs);
  std::vector<std::string> v2 = {
      "cov3d",
      "xys",
      "depth",
      "radii",
      "conics",
      "num_tile_hit",
  };
  check_is_nan(v2, ret);
  save_to_npy(v2, ret);
  return ret;
}

#ifdef _METAL_
void ProjectGaussian::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  for (auto& o : outputs) {
    // Not sure whether it will be set to all zero.
    o.set_data(mx::allocator::malloc(o.nbytes()));
    std::memset(o.data<void>(), 0, o.nbytes());
  }

  auto& means3d = inputs[0];
  auto& scales = inputs[1];
  auto& quats = inputs[2];
  auto& viewmat = inputs[3];
  auto& projmat = inputs[4];

  auto intrins = mx::array({pgp.fx, pgp.fy, pgp.cx, pgp.cy}, mx::float32);
  auto imagesize = mx::array({pgp.image_width, pgp.image_height}, mx::uint32);
  auto tile_bounds = mx::array(
      {
          std::get<0>(pgp.tile_bounds),
          std::get<1>(pgp.tile_bounds),
          std::get<2>(pgp.tile_bounds),
      },
      mx::uint32);

  auto& cov3d = outputs[0]; // (N, 6)
  auto& xys = outputs[1]; // (N, 2)
  auto& depth = outputs[2]; // (N, )
  auto& radii = outputs[3]; // (N, )
  auto& conics = outputs[4]; // (N, 3)
  auto& num_tile_hit = outputs[5]; // (N, )

  const int N = means3d.shape(0);

  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  std::string kname = "project_gaussians_forward_kernel";
  auto lib = d.get_library("mlx_ext", current_binary_dir());
  auto kernel = d.get_kernel(kname, lib);
  auto& compute_encoder = d.get_command_encoder(s.index);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_bytes(N, 0);
  compute_encoder.set_input_array(means3d, 1);
  compute_encoder.set_input_array(scales, 2);
  compute_encoder.set_bytes(pgp.glob_scale, 3);
  compute_encoder.set_input_array(quats, 4);
  compute_encoder.set_input_array(viewmat, 5);
  compute_encoder.set_input_array(projmat, 6);
  compute_encoder.set_input_array(intrins, 7);
  compute_encoder.set_input_array(imagesize, 8);
  compute_encoder.set_input_array(tile_bounds, 9);
  compute_encoder.set_bytes(pgp.clip_thresh, 10);
  compute_encoder.set_output_array(cov3d, 11);
  compute_encoder.set_output_array(xys, 12);
  compute_encoder.set_output_array(depth, 13);
  compute_encoder.set_output_array(radii, 14);
  compute_encoder.set_output_array(conics, 15);
  compute_encoder.set_output_array(num_tile_hit, 16);

  const int maxThread = kernel->maxTotalThreadsPerThreadgroup();
  size_t tgp_size = std::min(N, maxThread);
  MTL::Size thread_group_size = MTL::Size(tgp_size, 1, 1);
  MTL::Size grid_size = MTL::Size(N, 1, 1);
  compute_encoder.dispatch_threads(grid_size, thread_group_size);
}
#else
void ProjectGaussian::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& out) {
  throw std::runtime_error("BinningTile has no GPU implementation.");
}
#endif

std::vector<mx::array> ProjectGaussian::jvp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& tangents,
    const std::vector<int>& argnums) {
  throw std::runtime_error("ProjectGaussian Not Supported jvp");
}

/** The vector-Jacobian product. */
std::vector<mx::array> ProjectGaussian::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>& outputs) {
  auto means3d = primals[0];
  auto scales = primals[1];
  auto quats = primals[2];
  auto viewmat = primals[3];
  auto projmat = primals[4];

  auto& cov3d = outputs[0]; // (N, 6)
  auto& xys = outputs[1]; // (N, 2)
  auto& depth = outputs[2]; // (N, )
  auto& radii = outputs[3]; // (N, )
  auto& conics = outputs[4]; // (N, 3)
  auto& num_tile_hit = outputs[5]; // (N, )

  // auto v_cov3d = cotangents[0];
  auto v_xy = cotangents[1];
  auto v_depth = cotangents[2];
  auto v_radii = cotangents[3];
  auto v_conics = cotangents[4];
  // auto v_num_tile_hit = cotangents[5];
  

  struct my_ext::ProjectGaussianBackwardParameter pgbp = {
      .glob_scale = pgp.glob_scale,
      .fx = pgp.fx,
      .fy = pgp.fy,
      .cx = pgp.cx,
      .cy = pgp.cy,
      .image_height = pgp.image_height,
      .image_width = pgp.image_width,
      .tile_size = pgp.tile_size,
      .tile_bounds = pgp.tile_bounds,
      .clip_thresh = pgp.clip_thresh,
  };

  struct my_ext::ProjectGaussianBackwardInputParameter pgbip = {
      .means3d = means3d,
      .scales = scales,
      .quats = quats,
      .viewmat = viewmat,
      .projmat = projmat,
      .cov3d = cov3d,
      .radii = radii,
      .conics = conics,
      .v_xy = v_xy,
      .v_depth = v_depth,
      .v_conic = v_conics,
      .s = stream(),
      .pgbp = pgbp,
  };

  auto backward_result = project_gaussian_backward(pgbip);
  // auto& v_cov2d = backward_result[0];
  // auto& v_cov3d = backward_result[1];
  auto& v_mean3d = backward_result[2];
  auto& v_scale = backward_result[3];
  auto& v_quat = backward_result[4];
  std::vector<mx::array> vjps;

  for (int a : argnums) {
    switch (a) {
      case 0:
        vjps.push_back(v_mean3d);
        break;
      case 1:
        vjps.push_back(v_scale);
        break;
      case 2:
        vjps.push_back(v_quat);
        break;
      default:
        vjps.push_back(mx::zeros_like(primals[a]));
        break;
    }
  }
  return vjps;
}

void ProjectGaussian::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  // Do nothing
}

std::pair<std::vector<mx::array>, std::vector<int>> ProjectGaussian::vmap(
    const std::vector<mx::array>& inputs,
    const std::vector<int>& axes) {
  throw std::runtime_error("No vmap implementation.");
}

bool ProjectGaussian::is_equivalent(const Primitive& other) const {
  return false;
}
} // namespace my_ext
