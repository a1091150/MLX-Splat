#include <iostream>
#include "mlx/mlx.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

#include "gaussian/binning_gaussian.h"
#include "gaussian/binning_tile.h"
#include "gaussian/project_gaussian.h"
#include "gaussian/rasterize_gaussian.h"
#include "gaussian_backward/rasterize_gaussian_backward.h"
#include "template/template.h"

void project_gaussian_test() {
  constexpr int width = 256;
  constexpr int height = 256;
  constexpr int tile_size = 16;

  constexpr float pi = 3.14159265358979323846;
  constexpr int BLOCK_X = 16;
  constexpr int BLOCK_Y = 16;
  constexpr int BLOCK_SIZE = (BLOCK_X * BLOCK_Y);
  constexpr int N = 1 << 10;
  auto test_image = mx::ones({height, width, 3});

  float fovx = pi / 2.0;
  float focal = 0.5 * static_cast<float>(width) / std::tan(0.5 * fovx);
  auto tile_bounds = std::make_tuple(
      (width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);

  auto means = 2.0 * (mx::random::uniform({N, 3}) - 0.5);
  auto scales = mx::random::uniform({N, 3});
  auto rgbs = mx::random::uniform({N, 3});

  auto u = mx::random::uniform({N, 1});
  auto v = mx::random::uniform({N, 1});
  auto w = mx::random::uniform({N, 1});

  auto quats = mx::concatenate(
      {
          mx::sqrt(1.0 - u) * mx::sin(2.0 * pi * v),
          mx::sqrt(1.0 - u) * mx::sin(2.0 * pi * v),
          mx::sqrt(u) * mx::sin(2.0 * pi * w),
          mx::sqrt(u) * mx::cos(2.0 * pi * w),
      },
      1);

  auto opacities = mx::ones({N, 1});

  auto viewmat = mx::array(
      {1.0,
       0.0,
       0.0,
       0.0,

       0.0,
       1.0,
       0.0,
       0.0,

       0.0,
       0.0,
       1.0,
       8.0,

       0.0,
       0.0,
       0.0,
       1.0},
      mx::float32);

  auto projmat = viewmat;

  struct my_ext::ProjectGaussianParameter pgp = {
      .glob_scale = 1.0,
      .fx = focal,
      .fy = focal,
      .cx = width / 2,
      .cy = height / 2,
      .image_height = height,
      .image_width = width,
      .tile_size = 16,
      .tile_bounds = tile_bounds,
      .clip_thresh = 0.01,
  };

  struct my_ext::ProjectGaussianInputParameter pgip = {
      .means3d = means,
      .scales = scales,
      .quats = quats,
      .viewmat = viewmat,
      .projmat = projmat,
      .s = mx::Device::gpu,
      .pgp = pgp};

  auto r1 = my_ext::gaussian_test(pgip);
  mx::eval(r1);

  auto& cov3d = r1[0];
  auto& xys = r1[1];
  auto& depth = r1[2];
  auto& radii = r1[3];
  auto& conics = r1[4];
  auto& num_tile_hit = r1[5];

  // for (auto& r : r1) {
  //   std::cout << r.shape() << std::endl;
  //   std::cout << r << std::endl;
  // }

  auto cum_tiles_hit = mx::cumsum(num_tile_hit, false, true);
  // Force Update
  mx::eval(cum_tiles_hit);
  int32_t* raw_pointer = cum_tiles_hit.data<int32_t>();
  const int num_intersects = raw_pointer[N - 1];
  std::cout << "Intersections " << num_intersects << std::endl;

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

  auto sorted_indices = mx::argsort(isect_ids_unsorted);
  auto isect_ids_sorted = mx::take(isect_ids_unsorted, sorted_indices);
  auto gaussian_ids_sorted = mx::take(gaussian_ids_unsorted, sorted_indices);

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

  //   mx::eval(tile_bins);

  //   std::cout << isect_ids_unsorted.shape() << std::endl;
  //   std::cout << isect_ids_unsorted << std::endl;

  //   std::cout << isect_ids_sorted.shape() << std::endl;
  //   std::cout << isect_ids_sorted << std::endl;

  //   std::cout << tile_bins.shape() << std::endl;
  //   std::cout << tile_bins << std::endl;

  struct my_ext::RasterizeGaussianParameter rgp = {
      .block_x = BLOCK_X,
      .block_y = BLOCK_Y,
      .image_height = height,
      .image_width = width,
  };

  auto background = mx::zeros({3}, mx::float32);
  struct my_ext::RasterizeGaussianInputParameter rgip = {
      .gaussian_ids_sorted = gaussian_ids_sorted,
      .tile_bins = tile_bins,
      .xys = xys,
      .conics = conics,
      .sigmoid_rgbs = mx::sigmoid(rgbs),
      .sigmoid_opacities = mx::sigmoid(opacities),
      .background = background,
      .rgp = rgp,
  };

  auto r4 = my_ext::rasterize_gaussian_test(rgip);
  auto& output_image = r4[0];
  auto& final_ts = r4[1];
  auto& final_idx = r4[2];
  mx::eval(output_image);

  std::cout << output_image.shape() << std::endl;
  std::cout << output_image << std::endl;

  struct my_ext::RasterizeGaussianBackwardParameter rgbp = {
      .image_height = rgp.image_height,
      .image_width = rgp.image_width,
      .block_x = rgp.block_x,
      .block_y = rgp.block_y,
      .tile_bounds = rgp.tile_bounds,
  };

  auto v_output_alpha =
      mx::zeros({output_image.shape(0), output_image.shape(1)}, mx::float32);

  struct my_ext::RasterizeGaussianBackwardInputParameter rgbip = {
      .gaussian_ids_sorted = gaussian_ids_sorted,
      .tile_bins = tile_bins,
      .xys = xys,
      .conics = conics,
      .sigmoid_rgbs = mx::sigmoid(rgbs),
      .sigmoid_opacities = mx::sigmoid(opacities),
      .background = background,
      .final_ts = final_ts,
      .final_idx = final_idx,
      .v_output = mx::zeros_like(output_image),
      .v_output_alpha = v_output_alpha,
      .s = mx::Device::gpu,
      rgbp = rgbp,
  };

  auto backward_result = my_ext::rasterize_gaussian_backward(rgbip);
  mx::eval(backward_result);
  auto& v_xy = backward_result[0];
  auto& v_conic = backward_result[1];
  auto& v_colors = backward_result[2];
  auto& v_opacity = backward_result[3];
}

#include <iomanip>
#include <iostream>

// 假設 r1 是一個包含多個 mx::array 的 vector/tuple
// r1[0]: cov3d (N, 6)
// r1[1]: xys (N, 2)
// r1[2]: depths (N)
// r1[3]: radii (N)
// r1[4]: conics (N, 3)
// r1[5]: num_tiles_hit (N)

void print_full_results(const std::vector<mx::array>& r1) {
  // 嚴格對應你提供的名稱順序
  std::vector<std::string> name = {
      "cov3d", // [N, 6]
      "xys", // [N, 2]
      "depth", // [N]
      "radii", // [N]
      "conics", // [N, 3]
      "num_tile_hit", // [N]
  };

  if (r1.size() != name.size()) {
    std::cout << "Warning: Result size mismatch!" << std::endl;
  }

  for (int i = 0; i < r1.size(); i++) {
    auto& r = r1[i];
    std::cout << "========================================" << std::endl;
    std::cout << name[i] << " " << r.shape() << std::endl;
    std::cout << "----------------------------------------" << std::endl;

    int N = r.shape(0); // 應該是 256
    int dim = (r.ndim() > 1) ? r.shape(1) : 1;

    std::cout << "[";

    // 處理浮點數類型 (cov3d, xys, depth, conics)
    if (r.dtype() == mx::float32) {
      const float* ptr = r.data<float>();
      for (int j = 0; j < N; j++) {
        if (dim > 1)
          std::cout << "[";
        for (int k = 0; k < dim; k++) {
          // 使用 fixed 確保小數點對齊，方便觀察 31.500092 這種數值
          std::cout << std::fixed << std::setprecision(6) << ptr[j * dim + k]
                    << (k == dim - 1 ? "" : ", ");
        }
        if (dim > 1)
          std::cout << "]";

        // 每行顯示 1 個 (針對多維) 或 8 個 (針對單維) 數據
        if (j == N - 1) {
          std::cout << "]" << std::endl;
        } else {
          if (dim > 1)
            std::cout << ",\n ";
          else
            std::cout << (j % 8 == 7 ? ",\n " : ", ");
        }
      }
    }
    // 處理整數類型 (radii, num_tile_hit)
    else {
      const int* ptr = r.data<int>();
      for (int j = 0; j < N; j++) {
        std::cout << std::setw(4) << ptr[j];
        if (j == N - 1) {
          std::cout << "]" << std::endl;
        } else {
          std::cout << (j % 16 == 15 ? ",\n " : ", ");
        }
      }
    }
    std::cout << std::endl;
  }
}

void project_gaussian_test2() {
  constexpr int width = 256;
  constexpr int height = 256;
  constexpr int tile_size = 16;
  constexpr float pi = 3.14159265358979323846f;

  int tile_x = width / tile_size;
  int tile_y = height / tile_size;
  int N = tile_x * tile_y; // 256

  // 1. 設置矩陣為單位陣 (Identity)
  // 因為 Metal 裡的 transform_4x4 會用到 viewmat[3, 7, 11] 作為平移
  // 我們保持單位陣，這樣 p_world 就等於 p_view，w 就等於 1.0
  auto identity_mat = mx::array(
      {1.0f, 0.0f, 0.0f, 0.0f,
       0.0f, 1.0f, 0.0f, 0.0f,
       0.0f, 0.0f, 1.0f, 0.0f,
       0.0f, 0.0f, 0.0f, 1.0f},
      mx::float32);

  // 2. 生成符合 NDC 邏輯的 Means3D
  std::vector<float> means_host(N * 3);
  for (int ty = 0; ty < tile_y; ++ty) {
      for (int tx = 0; tx < tile_x; ++tx) {
          int idx = ty * tile_x + tx;
          
          // 目標像素中心
          float px = tx * tile_size + tile_size * 0.5f; // 第一個點是 8.0
          float py = ty * tile_size + tile_size * 0.5f;

          // 根據 ndc2pix 的反向公式計算 NDC:
          // pix = 0.5 * W * ndc + cx - 0.5  =>  ndc = (pix + 0.5 - cx) / (0.5 * W)
          float ndc_x = (px + 0.5f - 128.0f) / 128.0f;
          float ndc_y = (py + 0.5f - 128.0f) / 128.0f;

          // 因為 projmat 是單位陣，且 w = 1.0，所以 p_world 就直接填入 ndc 座標
          // 深度 z 設為 1.0，這樣 1/w 剛好是 1.0
          means_host[idx * 3 + 0] = ndc_x;
          means_host[idx * 3 + 1] = ndc_y;
          means_host[idx * 3 + 2] = 1.0f;
      }
  }
  auto means = mx::array(means_host.data(), {N, 3}, mx::float32);

  // 3. 其他參數保持穩定
  auto scales = mx::full({N, 3}, 0.01f, mx::float32);
  std::vector<float> quats_host(N * 4, 0.0f);
  for (int i = 0; i < N; ++i) quats_host[i * 4 + 3] = 1.0f;
  auto quats = mx::array(quats_host.data(), {N, 4}, mx::float32);

  // 4. 配置參數
  float fovx = pi / 2.0f;
  float focal = 0.5f * width / std::tan(0.5f * fovx); // 128

  auto tile_bounds = std::make_tuple(tile_x, tile_y, 1);

  struct my_ext::ProjectGaussianParameter pgp = {
      .glob_scale = 1.0f,
      .fx = focal,
      .fy = focal,
      .cx = 128.0f,
      .cy = 128.0f,
      .image_height = height,
      .image_width = width,
      .tile_size = tile_size,
      .tile_bounds = tile_bounds,
      .clip_thresh = 0.01f,
  };

  struct my_ext::ProjectGaussianInputParameter pgip = {
      .means3d = means,
      .scales = scales,
      .quats = quats,
      .viewmat = identity_mat,
      .projmat = identity_mat,
      .s = mx::Device::gpu,
      .pgp = pgp};

  auto r1 = my_ext::gaussian_test(pgip);
  mx::eval(r1);
  
  // 使用之前寫的 print 函數檢視結果
  print_full_results(r1);
}

int main() {
  project_gaussian_test2();
  return 0;
}
