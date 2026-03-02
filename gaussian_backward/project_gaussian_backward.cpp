#include "project_gaussian_backward.h"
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

std::vector<mx::array> project_gaussian_backward(
    struct ProjectGaussianBackwardInputParameter pgbip) {
  auto prim = std::make_shared<ProjectionGaussianBackward>(
      to_stream(pgbip.s), pgbip.pgbp);

  const int N = pgbip.means3d.shape(0);

  auto output_shapes = std::vector<mx::Shape>{
      {N, 3},
      {N, 6},
      {N, 3},
      {N, 3},
      {N, 4},
  };

  auto output_type = std::vector<mx::Dtype>(output_shapes.size(), mx::float32);

  std::vector<mx::array> inputs = {
      mx::contiguous(pgbip.means3d),
      mx::contiguous(pgbip.scales),
      mx::contiguous(pgbip.quats),
      mx::contiguous(pgbip.viewmat),
      mx::contiguous(pgbip.projmat),
      mx::contiguous(pgbip.cov3d),
      mx::contiguous(pgbip.radii),
      mx::contiguous(pgbip.conics),
      mx::contiguous(pgbip.v_xy),
      mx::contiguous(pgbip.v_depth),
      mx::contiguous(pgbip.v_conic),
  };

  std::vector<std::string> vv = {
      "means3d",
      "scales",
      "quats",
      "viewmat",
      "projmat",
      "cov3d",
      "radii",
      "conics",
      "v_xy",
      "v_depth",
      "v_conic",
  };
  check_is_nan(vv, inputs);
  save_to_npy(vv, inputs);

  auto ret = mx::array::make_arrays(output_shapes, output_type, prim, inputs);
  std::vector<std::string> v2 = {
      "v_cov2d",
      "v_cov3d",
      "v_mean3d",
      "v_scale",
      "v_quat",
  };
  check_is_nan(v2, ret);
  save_to_npy(v2, ret);
  return ret;
}

#ifdef _METAL_
void ProjectionGaussianBackward::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
    std::memset(o.data<void>(), 0, o.nbytes());
  }

  auto& means3d = inputs[0];
  auto& scales = inputs[1];
  auto& quats = inputs[2];
  auto& viewmat = inputs[3];
  auto& projmat = inputs[4];
  auto& cov3d = inputs[5];
  auto& radii = inputs[6];
  auto& conics = inputs[7];
  auto& v_xy = inputs[8];
  auto& v_depth = inputs[9];
  auto& v_conic = inputs[10];

  auto& v_cov2d = outputs[0];
  auto& v_cov3d = outputs[1];
  auto& v_mean3d = outputs[2];
  auto& v_scale = outputs[3];
  auto& v_quat = outputs[4];

  auto intrins = mx::array({pgbp.fx, pgbp.fy, pgbp.cx, pgbp.cy}, mx::float32);
  auto imagesize = mx::array({pgbp.image_width, pgbp.image_height}, mx::uint32);

  const int N = means3d.shape(0);

  auto& s = stream();
  auto& d = mx::metal::device(s.device);

  std::string kname = "project_gaussians_backward_kernel";
  auto lib = d.get_library("mlx_ext", current_binary_dir());
  auto kernel = d.get_kernel(kname, lib);
  auto& compute_encoder = d.get_command_encoder(s.index);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_bytes(N, 0);
  compute_encoder.set_input_array(means3d, 1);
  compute_encoder.set_input_array(scales, 2);
  compute_encoder.set_bytes(pgbp.glob_scale, 3);
  compute_encoder.set_input_array(quats, 4);
  compute_encoder.set_input_array(viewmat, 5);
  compute_encoder.set_input_array(projmat, 6);
  compute_encoder.set_input_array(intrins, 7);
  compute_encoder.set_input_array(imagesize, 8);
  compute_encoder.set_input_array(cov3d, 9);
  compute_encoder.set_input_array(radii, 10);
  compute_encoder.set_input_array(conics, 11);
  compute_encoder.set_input_array(v_xy, 12);
  compute_encoder.set_input_array(v_depth, 13);
  compute_encoder.set_input_array(v_conic, 14);

  compute_encoder.set_output_array(v_cov2d, 15);
  compute_encoder.set_output_array(v_cov3d, 16);
  compute_encoder.set_output_array(v_mean3d, 17);
  compute_encoder.set_output_array(v_scale, 18);
  compute_encoder.set_output_array(v_quat, 19);

  const int maxThread = kernel->maxTotalThreadsPerThreadgroup();
  size_t tgp_size = std::min(N, maxThread);
  MTL::Size thread_group_size = MTL::Size(tgp_size, 1, 1);
  MTL::Size grid_size = MTL::Size(N, 1, 1);
  compute_encoder.dispatch_threads(grid_size, thread_group_size);
}
#else
void ProjectionGaussianBackward::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& out) {
  throw std::runtime_error("BinningTile has no GPU implementation.");
}
#endif

std::vector<mx::array> ProjectionGaussianBackward::jvp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& tangents,
    const std::vector<int>& argnums) {
  throw std::runtime_error("Not Supported");
}

/** The vector-Jacobian product. */
std::vector<mx::array> ProjectionGaussianBackward::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>& aux) {
  throw std::runtime_error("Not Supported");
}

void ProjectionGaussianBackward::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  // Do nothing
}

std::pair<std::vector<mx::array>, std::vector<int>>
ProjectionGaussianBackward::vmap(
    const std::vector<mx::array>& inputs,
    const std::vector<int>& axes) {
  throw std::runtime_error("No vmap implementation.");
}

bool ProjectionGaussianBackward::is_equivalent(const Primitive& other) const {
  return false;
}
} // namespace my_ext