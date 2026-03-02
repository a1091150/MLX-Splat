#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <nanobind/ndarray.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>
#include <nanobind/typing.h>

#include <iostream>
#include <unordered_map>

#include "mlx/array.h"
#include "mlx/mlx.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

#include <iostream>
#include "mlx/mlx.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

#include "gaussian/binning_gaussian.h"
#include "gaussian/binning_tile.h"
#include "gaussian/project_gaussian.h"
#include "gaussian/rasterize_gaussian.h"
#include "gaussian/spherical_harmonics.h"
#include "gaussian_backward/project_gaussian_backward.h"
#include "gaussian_backward/rasterize_gaussian_backward.h"
#include "gaussian_backward/spherical_harmonics_backward.h"
#include "helper/helper.h"
#include "template/template.h"

namespace mx = mlx::core;
namespace nb = nanobind;
using namespace nb::literals;

void hello_world(int x) {
  std::cout << "Hello World! " << x << std::endl;
}

std::unordered_map<std::string, mx::array> spherical_harmonics(
    const std::unordered_map<std::string, mx::array>& mm,
    unsigned int num_points,
    unsigned int degree,
    unsigned int degrees_to_use) {
  auto match = {
      mm.find("view_direction"),
      mm.find("coefficient"),
  };

  auto& view_direction = mm.at("view_direction");
  auto& coefficient = mm.at("coefficient");

  for (auto it : match) {
    if (it == mm.end())
      return {};
  }

  unsigned num_bases = my_ext::num_sh_bases(degree);
  if (coefficient.ndim() != 3 || coefficient.shape(0) != num_points ||
      coefficient.shape(1) != num_bases || coefficient.shape(2) != 3) {
    // coefficient's shape: [N, D, 3]
    return {};
  }

  struct my_ext::SphericalHarmonicsParameter shp = {
      .num_points = num_points,
      .degree = degree,
      .degrees_to_use = degrees_to_use,
  };

  struct my_ext::SphericalHarmonicsInputParameter ship = {
      .view_direction = view_direction,
      .coefficient = coefficient,
      .s = mx::Device::gpu,
      .shp = shp,
  };
  auto ret = my_ext::spherical_harmonics_forward(ship);
  auto& rgbs = ret[0];
  return {
      {"rgbs", rgbs},
  };
}

std::unordered_map<std::string, mx::array> spherical_harmonics_backward(
    const std::unordered_map<std::string, mx::array>& mm,
    unsigned int num_points,
    unsigned int degree,
    unsigned int degrees_to_use) {
  auto match = {
      mm.find("view_direction"),
      mm.find("v_rgbs"),
  };

  auto& view_direction = mm.at("view_direction");
  auto& v_rgbs = mm.at("v_rgbs");

  for (auto it : match) {
    if (it == mm.end())
      return {};
  }

  struct my_ext::SphericalHarmonicsBackwardParameter shbp = {
      .num_points = num_points,
      .degree = degree,
      .degrees_to_use = degrees_to_use,
  };

  struct my_ext::SphericalHarmonicsBackwardInputParameter shbip = {
      .view_direction = view_direction,
      .v_rgbs = v_rgbs,
      .s = mx::Device::gpu,
      .shbp = shbp,
  };

  auto ret = my_ext::spherical_harmonics_backward(shbip);
  auto& v_coefficient = ret[0];
  return {
      {"v_coefficient", v_coefficient},
  };
}

std::unordered_map<std::string, mx::array> project_gaussian(
    const std::unordered_map<std::string, mx::array>& mm,
    const int width,
    const int height,
    const int tile_size,
    const int block_x,
    const int block_y,
    const float fx,
    const float fy,
    const float cx,
    const float cy) {
  auto match = {
      mm.find("means"),
      mm.find("scales"),
      mm.find("quats"),
      mm.find("opacities"),
      mm.find("viewmat"),
      mm.find("projmat"),
  };

  for (auto it : match) {
    if (it == mm.end())
      return {};
  }

  const mx::array& means = mm.at("means");
  const mx::array& scales = mm.at("scales");
  const mx::array& quats = mm.at("quats");
  const mx::array& opacities = mm.at("opacities");
  const mx::array& viewmat = mm.at("viewmat");
  const mx::array& projmat = mm.at("projmat");

  auto tile_bounds = std::make_tuple(
      (width + block_x - 1) / block_x, (height + block_y - 1) / block_y, 1);

  struct my_ext::ProjectGaussianParameter pgp = {
      .glob_scale = 1.0,
      .fx = fx,
      .fy = fy,
      .cx = cx,
      .cy = cy,
      .image_height = height,
      .image_width = width,
      .tile_size = tile_size,
      .tile_bounds = tile_bounds,
      .clip_thresh = 0.2,
  };

  struct my_ext::ProjectGaussianInputParameter pgip = {
      .means3d = means,
      .scales = scales,
      .quats = quats,
      .viewmat = viewmat,
      .projmat = projmat,
      .s = mx::Device::gpu,
      .pgp = pgp,
  };

  auto r1 = my_ext::gaussian_test(pgip);
  auto& cov3d = r1[0];
  auto& xys = r1[1];
  auto& depth = r1[2];
  auto& radii = r1[3];
  auto& conics = r1[4];
  auto& num_tile_hit = r1[5];

  return {
      {"cov3d", cov3d},
      {"xys", xys},
      {"depth", depth},
      {"radii", radii},
      {"conics", conics},
      {"num_tile_hit", num_tile_hit},
  };
}

std::pair<std::unordered_map<std::string, mx::array>, int> binning_gaussian(
    const std::unordered_map<std::string, mx::array>& mm,
    const int width,
    const int height,
    const int block_x,
    const int block_y) {
  auto match = {
      mm.find("xys"),
      mm.find("depth"),
      mm.find("num_tile_hit"),
      mm.find("radii"),
  };

  for (auto it : match) {
    if (it == mm.end())
      return {{}, 0};
  }

  const mx::array& xys = mm.at("xys");
  const mx::array& depth = mm.at("depth");
  const mx::array& num_tile_hit = mm.at("num_tile_hit");
  const mx::array& radii = mm.at("radii");

  auto tile_bounds = std::make_tuple(
      (width + block_x - 1) / block_x, (height + block_y - 1) / block_y, 1);

  auto cum_tiles_hit = mx::cumsum(num_tile_hit, false, true);
  mx::eval(cum_tiles_hit);
  int32_t* raw_pointer = cum_tiles_hit.data<int32_t>();
  const int num_intersects = raw_pointer[cum_tiles_hit.shape(0) - 1];

  struct my_ext::BinningGaussianParameter bgp = {
      .num_intersects = num_intersects,
      .tile_bounds = tile_bounds,
  };

  struct my_ext::BinningGaussianInputParameter bgip = {
      .xys = xys,
      .depth = depth,
      .cum_tiles_hit = cum_tiles_hit,
      .radii = radii,
      .s = mx::Device::gpu,
      .bgp = bgp,
  };

  auto r2 = my_ext::binning_gaussian_test(bgip);
  auto& gaussian_ids_unsorted = r2[0];
  auto& isect_ids_unsorted = r2[1];

  return {
      {
          {"gaussian_ids_unsorted", gaussian_ids_unsorted},
          {"isect_ids_unsorted", isect_ids_unsorted},
      },
      num_intersects};
}

std::unordered_map<std::string, mx::array> binning_tile_gaussian(
    const std::unordered_map<std::string, mx::array>& mm,
    const int num_intersects) {
  auto match = {
      mm.find("isect_ids_sorted"),
  };

  for (auto it : match) {
    if (it == mm.end())
      return {};
  }

  const mx::array& isect_ids_sorted = mm.at("isect_ids_sorted");

  struct my_ext::BinningTileParameter btp = {
      .num_intersects = num_intersects,
  };

  struct my_ext::BinningTileInputParameter btip = {
      .isect_ids_sorted = isect_ids_sorted,
      .s = mx::Device::gpu,
      .btp = btp,
  };

  auto r3 = my_ext::binning_tile_test(btip);
  auto& tile_bins = r3[0];
  return {
      {"tile_bins", tile_bins},
  };
}

std::unordered_map<std::string, mx::array> rasterize_gaussian(
    const std::unordered_map<std::string, mx::array>& mm,
    const int width,
    const int height,
    const int block_x,
    const int block_y) {
  auto match = {
      mm.find("gaussian_ids_sorted"),
      mm.find("tile_bins"),
      mm.find("xys"),
      mm.find("conics"),
      mm.find("sigmoid_rgbs"),
      mm.find("sigmoid_opacities"),
      mm.find("background"),
  };

  for (auto it : match) {
    if (it == mm.end())
      return {};
  }

  const auto& gaussian_ids_sorted = mm.at("gaussian_ids_sorted");
  const auto& tile_bins = mm.at("tile_bins");

  const auto& xys = mm.at("xys");
  const auto& conics = mm.at("conics");
  const auto& sigmoid_rgbs = mm.at("sigmoid_rgbs");
  const auto& sigmoid_opacities = mm.at("sigmoid_opacities");

  const auto& background = mm.at("background");

  auto tile_bounds = std::make_tuple(
      (width + block_x - 1) / block_x, (height + block_y - 1) / block_y, 1);

  struct my_ext::RasterizeGaussianParameter rgp = {
      .block_x = block_x,
      .block_y = block_y,
      .image_height = height,
      .image_width = width,
      .tile_bounds = tile_bounds,
  };

  struct my_ext::RasterizeGaussianInputParameter rgip = {
      .gaussian_ids_sorted = gaussian_ids_sorted,
      .tile_bins = tile_bins,
      .xys = xys,
      .conics = conics,
      .sigmoid_rgbs = sigmoid_rgbs,
      .sigmoid_opacities = sigmoid_opacities,
      .background = background,
      .rgp = rgp,
  };

  auto r4 = my_ext::rasterize_gaussian_test(rgip);
  auto& output_image = r4[0];
  return {
      {"output_image", output_image},
  };
}

std::unordered_map<std::string, mx::array> project_gaussian_backward(
    const std::unordered_map<std::string, mx::array>& mm,
    const int width,
    const int height,
    const int tile_size,
    const int block_x,
    const int block_y,
    const float fx,
    const float fy,
    const float cx,
    const float cy) {
  auto match = {
      mm.find("means"),
      mm.find("scales"),
      mm.find("quats"),
      mm.find("viewmat"),
      mm.find("projmat"),
      mm.find("cov3d"),
      mm.find("radii"),
      mm.find("conics"),
      mm.find("v_xy"),
      mm.find("v_depth"),
      mm.find("v_conic"),
  };

  for (auto it : match) {
    if (it == mm.end())
      return {};
  }

  const auto& means = mm.at("means");
  const auto& scales = mm.at("scales");
  const auto& quats = mm.at("quats");
  const auto& viewmat = mm.at("viewmat");
  const auto& projmat = mm.at("projmat");
  const auto& cov3d = mm.at("cov3d");
  const auto& radii = mm.at("radii");
  const auto& conics = mm.at("conics");
  const auto& v_xy = mm.at("v_xy");
  const auto& v_depth = mm.at("v_depth");
  const auto& v_conic = mm.at("v_conic");
  constexpr float pi = 3.14159265358979323846;
  auto tile_bounds = std::make_tuple(
      (width + block_x - 1) / block_x, (height + block_y - 1) / block_y, 1);

  struct my_ext::ProjectGaussianBackwardParameter pgbp = {
      .glob_scale = 1.0,
      .fx = fx,
      .fy = fy,
      .cx = cx,
      .cy = cy,
      .image_height = height,
      .image_width = width,
      .tile_size = tile_size,
      .tile_bounds = tile_bounds,
      .clip_thresh = 0.2f,
  };

  struct my_ext::ProjectGaussianBackwardInputParameter pgbip = {
      .means3d = means,
      .scales = scales,
      .quats = quats,
      .viewmat = viewmat,
      .projmat = projmat,
      .cov3d = cov3d,
      .radii = radii,
      .conics = conics,
      .v_xy = v_xy,
      .v_depth = v_depth,
      .v_conic = v_conic,
      .s = mx::Device::gpu,
      .pgbp = pgbp,
  };

  auto r4 = my_ext::project_gaussian_backward(pgbip);
  auto& v_cov2d = r4[0];
  auto& v_cov3d = r4[1];
  auto& v_mean3d = r4[2];
  auto& v_scale = r4[3];
  auto& v_quat = r4[4];
  return {
      {"v_cov2d", v_cov2d},
      {"v_cov3d", v_cov3d},
      {"v_mean3d", v_mean3d},
      {"v_scale", v_scale},
      {"v_quat", v_quat},
  };
}

std::unordered_map<std::string, mx::array> rasterize_gaussian_backward(
    const std::unordered_map<std::string, mx::array>& mm,
    const int width,
    const int height,
    const int tile_size,
    const int block_x,
    const int block_y) {
  auto match = {
      mm.find("gaussian_ids_sorted"),
      mm.find("tile_bins"),
      mm.find("xys"),
      mm.find("conics"),
      mm.find("sigmoid_rgbs"),
      mm.find("sigmoid_opacities"),
      mm.find("background"),
      mm.find("final_ts"),
      mm.find("final_idx"),
      mm.find("v_output_image"),
  };

  for (auto it : match) {
    if (it == mm.end())
      return {};
  }

  const auto& gaussian_ids_sorted = mm.at("gaussian_ids_sorted");
  const auto& tile_bins = mm.at("tile_bins");
  const auto& xys = mm.at("xys");
  const auto& conics = mm.at("conics");
  const auto& sigmoid_rgbs = mm.at("sigmoid_rgbs");
  const auto& sigmoid_opacities = mm.at("sigmoid_opacities");
  const auto& background = mm.at("background");
  const auto& final_ts = mm.at("final_ts");
  const auto& final_idx = mm.at("final_idx");
  const auto& v_output_image = mm.at("v_output_image");

  auto v_output_alpha = mx::zeros(
      {v_output_image.shape(0), v_output_image.shape(1)}, mx::float32);

  constexpr float pi = 3.14159265358979323846;
  auto tile_bounds = std::make_tuple(
      (width + block_x - 1) / block_x, (height + block_y - 1) / block_y, 1);

  struct my_ext::RasterizeGaussianBackwardParameter rgbp = {
      .image_height = height,
      .image_width = width,
      .block_x = block_x,
      .block_y = block_y,
      .tile_bounds = tile_bounds,
  };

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
      .s = mx::Device::gpu,
      rgbp = rgbp,
  };
  auto ret = my_ext::rasterize_gaussian_backward(rgbip);
  auto& v_xy = ret[0];
  auto& v_conic = ret[1];
  auto& v_colors = ret[2];
  auto& v_opacity = ret[3];

  return {
      {"v_xy", v_xy},
      {"v_conic", v_conic},
      {"v_colors", v_colors},
      {"v_opacity", v_opacity},
  };
}

NB_MODULE(_mlx_3dgs_extension, m) {
  m.doc() = "3DGS(OpenSplat) with MLX backend";

  m.def(
      "spherical_harmonics",
      &spherical_harmonics,
      "inputs"_a,
      "num_points"_a,
      "degree"_a,
      "degrees_to_use"_a,
      R"(Test!)");

  m.def(
      "spherical_harmonics_backward",
      &spherical_harmonics_backward,
      "inputs"_a,
      "num_points"_a,
      "degree"_a,
      "degrees_to_use"_a,
      R"(Test!)");

  m.def(
      "project_gaussian",
      &project_gaussian,
      "inputs"_a,
      "width"_a,
      "height"_a,
      "tile_size"_a,
      "block_x"_a,
      "block_y"_a,
      "fx"_a,
      "fy"_a,
      "cx"_a,
      "cy"_a,
      R"(Test!)");

  m.def(
      "project_gaussian_backward",
      &project_gaussian_backward,
      "inputs"_a,
      "width"_a,
      "height"_a,
      "tile_size"_a,
      "block_x"_a,
      "block_y"_a,
      "fx"_a,
      "fy"_a,
      "cx"_a,
      "cy"_a,
      R"(Test!)");

  m.def(
      "binning_gaussian",
      &binning_gaussian,
      "inputs"_a,
      "width"_a,
      "height"_a,
      "block_x"_a,
      "block_y"_a,
      R"(Test!)");

  m.def(
      "binning_tile_gaussian",
      &binning_tile_gaussian,
      "inputs"_a,
      "num_intersects"_a,
      R"(Test!)");

  m.def(
      "rasterize_gaussian",
      &rasterize_gaussian,
      "inputs"_a,
      "width"_a,
      "height"_a,
      "block_x"_a,
      "block_y"_a,
      R"(Test!)");

  m.def(
      "rasterize_gaussian_backward",
      &rasterize_gaussian_backward,
      "inputs"_a,
      "width"_a,
      "height"_a,
      "tile_size"_a,
      "block_x"_a,
      "block_y"_a,
      R"(Test!)");

  m.def("hello_world", &hello_world, "x"_a, R"(Test!)");
}
