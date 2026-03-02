#include "rasterize_gaussian_backward.h"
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

std::vector<mx::array> rasterize_gaussian_backward(
    struct RasterizeGaussianBackwardInputParameter rgbip) {
  auto prim = std::make_shared<RasterizeGaussianBackward>(
      to_stream(rgbip.s), rgbip.rgbp);

  const int N = rgbip.xys.shape(0);
  const int channels = rgbip.sigmoid_rgbs.shape(1);
  auto output_shapes = std::vector<mx::Shape>{
      {N, 2},
      {N, 3},
      {N, channels},
      {N, 1},
      // {rgbip.rgbp.image_height, rgbip.rgbp.image_width, channels},
  };
  auto output_type =
      std::vector<mx::Dtype>(output_shapes.size(), rgbip.xys.dtype());

  std::vector<mx::array> inputs = {
      mx::contiguous(rgbip.gaussian_ids_sorted),
      mx::contiguous(rgbip.tile_bins),
      mx::contiguous(rgbip.xys),
      mx::contiguous(rgbip.conics),
      mx::contiguous(rgbip.sigmoid_rgbs),
      mx::contiguous(rgbip.sigmoid_opacities),
      mx::contiguous(rgbip.background),
      mx::contiguous(rgbip.final_ts),
      mx::contiguous(rgbip.final_idx),
      mx::contiguous(rgbip.v_output),
      mx::contiguous(rgbip.v_output_alpha),
  };

  std::vector<std::string> vv = {
      "gaussian_ids_sorted",
      "tile_bins",
      "xys",
      "conics",
      "sigmoid_rgbs",
      "sigmoid_opacities",
      "background",
      "final_ts",
      "final_idx",
      "v_output",
      "v_output_alpha",
  };
  check_is_nan(vv, inputs);
  save_to_npy(vv, inputs);

  auto ret = mx::array::make_arrays(output_shapes, output_type, prim, inputs);
  std::vector<std::string> v2 = {
      "v_xy",
      "v_conic",
      "v_colors",
      "v_opacity",
  };

  check_is_nan(v2, ret);
  save_to_npy(v2, ret);
  return ret;
}

#ifdef _METAL_
void RasterizeGaussianBackward::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
    std::memset(o.data<void>(), 0, o.nbytes());
  }

  auto& gaussian_ids_sorted = inputs[0];
  auto& tile_bins = inputs[1];
  auto& xys = inputs[2];
  auto& conics = inputs[3];
  auto& sigmoid_rgbs = inputs[4];
  auto& sigmoid_opacities = inputs[5];
  auto& background = inputs[6];
  auto& final_ts = inputs[7];
  auto& final_idx = inputs[8];
  auto& v_output = inputs[9];
  auto& v_output_alpha = inputs[10];

  auto& v_xy = outputs[0];
  auto& v_conic = outputs[1];
  auto& v_colors = outputs[2];
  auto& v_opacity = outputs[3];

  const int N = xys.shape(0);
  const int channels = sigmoid_rgbs.shape(1);

  auto image_size =
      mx::array({rgbp.image_width, rgbp.image_height}, mx::uint32);

  auto tile_bounds = mx::array(
      {std::get<0>(rgbp.tile_bounds),
       std::get<1>(rgbp.tile_bounds),
       std::get<2>(rgbp.tile_bounds)},
      mx::uint32);

  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  if (false) {
    auto& workspace = outputs[4];
    std::string kname = "nd_rasterize_backward_kernel";
    auto lib = d.get_library("mlx_ext", current_binary_dir());
    auto kernel = d.get_kernel(kname, lib);
    auto& compute_encoder = d.get_command_encoder(s.index);
    compute_encoder.set_compute_pipeline_state(kernel);

    compute_encoder.set_input_array(tile_bounds, 0);
    compute_encoder.set_input_array(image_size, 1);
    compute_encoder.set_bytes(channels, 2);
    compute_encoder.set_input_array(gaussian_ids_sorted, 3);
    compute_encoder.set_input_array(tile_bins, 4);
    compute_encoder.set_input_array(xys, 5);
    compute_encoder.set_input_array(conics, 6);
    compute_encoder.set_input_array(sigmoid_rgbs, 7);
    compute_encoder.set_input_array(sigmoid_opacities, 8);
    compute_encoder.set_input_array(background, 9);
    compute_encoder.set_input_array(final_ts, 10);
    compute_encoder.set_input_array(final_idx, 11);
    compute_encoder.set_input_array(v_output, 12);
    compute_encoder.set_input_array(v_output_alpha, 13);
    compute_encoder.set_output_array(v_xy, 14);
    compute_encoder.set_output_array(v_conic, 15);
    compute_encoder.set_output_array(v_colors, 16);
    compute_encoder.set_output_array(v_opacity, 17);
    compute_encoder.set_output_array(workspace, 18);
    MTL::Size thread_group_size = MTL::Size(rgbp.block_x, rgbp.block_y, 1);
    MTL::Size grid_size = MTL::Size(rgbp.image_width, rgbp.image_height, 1);
    compute_encoder.dispatch_threads(grid_size, thread_group_size);
  } else {
    std::string kname = "rasterize_backward_kernel";
    auto lib = d.get_library("mlx_ext", current_binary_dir());
    auto kernel = d.get_kernel(kname, lib);
    auto& compute_encoder = d.get_command_encoder(s.index);
    compute_encoder.set_compute_pipeline_state(kernel);

    compute_encoder.set_input_array(tile_bounds, 0);
    compute_encoder.set_input_array(image_size, 1);
    compute_encoder.set_input_array(gaussian_ids_sorted, 2);
    compute_encoder.set_input_array(tile_bins, 3);
    compute_encoder.set_input_array(xys, 4);
    compute_encoder.set_input_array(conics, 5);
    compute_encoder.set_input_array(sigmoid_rgbs, 6);
    compute_encoder.set_input_array(sigmoid_opacities, 7);
    compute_encoder.set_input_array(background, 8);
    compute_encoder.set_input_array(final_ts, 9);
    compute_encoder.set_input_array(final_idx, 10);
    compute_encoder.set_input_array(v_output, 11);
    compute_encoder.set_input_array(v_output_alpha, 12);
    compute_encoder.set_output_array(v_xy, 13);
    compute_encoder.set_output_array(v_conic, 14);
    compute_encoder.set_output_array(v_colors, 15);
    compute_encoder.set_output_array(v_opacity, 16);
    MTL::Size thread_group_size = MTL::Size(rgbp.block_x, rgbp.block_y, 1);
    MTL::Size grid_size = MTL::Size(rgbp.image_width, rgbp.image_height, 1);
    compute_encoder.dispatch_threads(grid_size, thread_group_size);
  }
}
#else
void RasterizeGaussianBackward::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& out) {
  throw std::runtime_error("BinningTile has no GPU implementation.");
}
#endif

std::vector<mx::array> RasterizeGaussianBackward::jvp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& tangents,
    const std::vector<int>& argnums) {
  throw std::runtime_error("Not Supported");
}

/** The vector-Jacobian product. */
std::vector<mx::array> RasterizeGaussianBackward::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>&) {
  throw std::runtime_error("Not Supported");
}

void RasterizeGaussianBackward::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  // Do nothing
}

std::pair<std::vector<mx::array>, std::vector<int>>
RasterizeGaussianBackward::vmap(
    const std::vector<mx::array>& inputs,
    const std::vector<int>& axes) {
  throw std::runtime_error("No vmap implementation.");
}

bool RasterizeGaussianBackward::is_equivalent(const Primitive& other) const {
  return false;
}
} // namespace my_ext
