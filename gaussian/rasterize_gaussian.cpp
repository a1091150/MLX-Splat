#include "rasterize_gaussian.h"
#include <iostream>
#include "../gaussian_backward/rasterize_gaussian_backward.h"
#include "../helper/helper.h"

#include "mlx/backend/common/utils.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/utils.h"

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif

namespace my_ext {
std::vector<mx::array> rasterize_gaussian_test(
    struct RasterizeGaussianInputParameter rgip) {
  auto prim = std::make_shared<RasterizeGaussian>(to_stream(rgip.s), rgip.rgp);

  const int image_width = rgip.rgp.image_width;
  const int image_height = rgip.rgp.image_height;
  const int channels = rgip.sigmoid_rgbs.shape(1);
  auto output_shapes = std::vector<mx::Shape>{
      {image_height, image_width, channels},
      {image_height, image_width},
      {image_height, image_width},
  };

  auto output_type = std::vector<mx::Dtype>{
      mx::float32,
      mx::float32,
      mx::int32,
  };

  std::vector<mx::array> inputs = {
      mx::contiguous(rgip.gaussian_ids_sorted),
      mx::contiguous(rgip.tile_bins),
      mx::contiguous(rgip.xys),
      mx::contiguous(rgip.conics),
      mx::contiguous(rgip.sigmoid_rgbs),
      mx::contiguous(rgip.sigmoid_opacities),
      mx::contiguous(rgip.background),
  };

  std::vector<std::string> vv = {
      "gaussian_ids_sorted",
      "tile_bins",
      "xys",
      "conics",
      "sigmoid_rgbs",
      "sigmoid_opacities",
      "background",
  };

  check_is_nan(vv, inputs);
  save_to_npy(vv, inputs);

  auto ret = mx::array::make_arrays(output_shapes, output_type, prim, inputs);

  std::vector<std::string> v2 = {
      "output_image",
      "final_ts",
      "final_idx",
  };
  check_is_nan(v2, ret);
  save_to_npy(v2, ret);
  return ret;
}

#ifdef _METAL_
void RasterizeGaussian::eval_gpu(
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

  auto& output_image = outputs[0];
  auto& final_ts = outputs[1];
  auto& final_idx = outputs[2];

  auto image_size =
      mx::array({rgp.image_width, rgp.image_height, 1, 0xDEAD}, mx::int32);

  auto tile_bounds = mx::array(
      {std::get<0>(rgp.tile_bounds),
       std::get<1>(rgp.tile_bounds),
       std::get<2>(rgp.tile_bounds),
       0xDEAD},
      mx::uint32);

  auto block_size = mx::array({rgp.block_x, rgp.block_y}, mx::int32);
  auto& s = stream();
  auto& d = mx::metal::device(s.device);

  const int channels = sigmoid_rgbs.shape(1);

  std::string kname = "nd_rasterize_forward_kernel";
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
  compute_encoder.set_output_array(final_ts, 9);
  compute_encoder.set_output_array(final_idx, 10);
  compute_encoder.set_output_array(output_image, 11);
  compute_encoder.set_input_array(background, 12);
  compute_encoder.set_input_array(block_size, 13);

  MTL::Size thread_group_size = MTL::Size(rgp.block_x, rgp.block_y, 1);
  MTL::Size grid_size = MTL::Size(rgp.image_width, rgp.image_height, 1);
  compute_encoder.dispatch_threads(grid_size, thread_group_size);
}
#else
void RasterizeGaussian::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& out) {
  throw std::runtime_error("BinningTile has no GPU implementation.");
}
#endif

std::vector<mx::array> RasterizeGaussian::jvp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& tangents,
    const std::vector<int>& argnums) {
  throw std::runtime_error("RasterizeGaussian Not Supported jvp");
}

/** The vector-Jacobian product. */
std::vector<mx::array> RasterizeGaussian::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>& outputs) {
  auto v_output_image = cotangents[0];
  // auto v_final_ts = cotangents[1];
  // auto v_final_idx = cotangents[2];

  auto gaussian_ids_sorted = primals[0];
  auto tile_bins = primals[1];
  auto xys = primals[2];
  auto conics = primals[3];
  auto sigmoid_rgbs = primals[4];
  auto sigmoid_opacities = primals[5];
  auto background = primals[6];

  const int N = xys.shape(0);
  const int channels = sigmoid_rgbs.shape(1);

  // auto& output_image = outputs[0];
  auto& final_ts = outputs[1];
  auto& final_idx = outputs[2];

  struct my_ext::RasterizeGaussianBackwardParameter rgbp = {
      .image_height = rgp.image_height,
      .image_width = rgp.image_width,
      .block_x = rgp.block_x,
      .block_y = rgp.block_y,
      .tile_bounds = rgp.tile_bounds,
  };

  auto v_output_alpha = mx::zeros(
      {v_output_image.shape(0), v_output_image.shape(1)}, mx::float32);

  struct my_ext::RasterizeGaussianBackwardInputParameter rgbip = {
      .gaussian_ids_sorted = gaussian_ids_sorted,
      .tile_bins = tile_bins,
      .xys = xys,
      .conics = conics,
      .sigmoid_rgbs = sigmoid_rgbs,
      .sigmoid_opacities = sigmoid_opacities,
      .background = background,
      .final_ts = final_ts,
      .final_idx = final_idx,
      .v_output = v_output_image,
      .v_output_alpha = v_output_alpha,
      .s = stream(),
      rgbp = rgbp,
  };

  auto backward_result = my_ext::rasterize_gaussian_backward(rgbip);
  auto& v_xy = backward_result[0];
  auto& v_conic = backward_result[1];
  auto& v_colors = backward_result[2];
  auto& v_opacity = backward_result[3];

  std::vector<mx::array> vjps;
  for (int a : argnums) {
    switch (a) {
      case 0:
      case 1:
        vjps.push_back(mx::zeros_like(primals[a]));
        break;
      case 2: // xys
        vjps.push_back(v_xy);
        break;
      case 3:
        vjps.push_back(v_conic);
        break;
      case 4:
        vjps.push_back(v_colors);
        break;
      case 5:
        vjps.push_back(v_opacity);
        break;
      case 6:
        vjps.push_back(mx::zeros_like(background));
        break;
      default:
        vjps.push_back(mx::array{});
        break;
    }
  }
  return vjps;
}

void RasterizeGaussian::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  // Do nothing
}

std::pair<std::vector<mx::array>, std::vector<int>> RasterizeGaussian::vmap(
    const std::vector<mx::array>& inputs,
    const std::vector<int>& axes) {
  throw std::runtime_error("No vmap implementation.");
}

bool RasterizeGaussian::is_equivalent(const Primitive& other) const {
  return false;
}
} // namespace my_ext