#pragma once

#include <iostream>
#include "mlx/mlx.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace mx = mlx::core;

namespace my_ext {

struct RasterizeGaussianBackwardParameter {
  int image_height;
  int image_width;
  int block_x;
  int block_y;
  std::tuple<int, int, int> tile_bounds;
};

struct RasterizeGaussianBackwardInputParameter {
  // forward input
  mx::array gaussian_ids_sorted, tile_bins, xys, conics, sigmoid_rgbs,
      sigmoid_opacities, background;
  mx::array final_ts, final_idx;
  mx::array v_output, v_output_alpha;
  //   backward input
  mx::StreamOrDevice s;
  struct RasterizeGaussianBackwardParameter rgbp;
};

std::vector<mx::array> rasterize_gaussian_backward(
    struct RasterizeGaussianBackwardInputParameter rgbip);

class RasterizeGaussianBackward : public mx::Primitive {
 public:
  explicit RasterizeGaussianBackward(
      mx::Stream stream,
      struct RasterizeGaussianBackwardParameter rgbp)
      : mx::Primitive(stream), rgbp(rgbp) {};

  /**
   * A primitive must know how to evaluate itself on the CPU/GPU
   * for the given inputs and populate the output array.
   *
   * To avoid unnecessary allocations, the evaluation function
   * is responsible for allocating space for the array.
   */
  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  /** The Jacobian-vector product. */
  std::vector<mx::array> jvp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& tangents,
      const std::vector<int>& argnums) override;

  /** The vector-Jacobian product. */
  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;

  /**
   * The primitive must know how to vectorize itself across
   * the given axes. The output is a pair containing the array
   * representing the vectorized computation and the axis which
   * corresponds to the output vectorized dimension.
   */
  std::pair<std::vector<mx::array>, std::vector<int>> vmap(
      const std::vector<mx::array>& inputs,
      const std::vector<int>& axes) override;

  /** The name of primitive. */
  const char* name() const override {
    return "RasterizeGaussianBackward";
  }

  /** Equivalence check **/
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  struct RasterizeGaussianBackwardParameter rgbp;
};
} // namespace my_ext