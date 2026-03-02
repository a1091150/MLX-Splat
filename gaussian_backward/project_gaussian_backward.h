#pragma once

#include <iostream>
#include "mlx/mlx.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace mx = mlx::core;

namespace my_ext {

struct ProjectGaussianBackwardParameter {
  float glob_scale;
  float fx, fy, cx, cy;
  int image_height, image_width;
  int tile_size;
  std::tuple<int, int, int> tile_bounds;
  float clip_thresh;
};

struct ProjectGaussianBackwardInputParameter {
  mx::array means3d, scales, quats, viewmat, projmat;
  mx::array cov3d, radii, conics;
  mx::array v_xy, v_depth, v_conic;
  mx::StreamOrDevice s;
  struct ProjectGaussianBackwardParameter pgbp;
};

std::vector<mx::array> project_gaussian_backward(
    struct ProjectGaussianBackwardInputParameter pgbip);

class ProjectionGaussianBackward : public mx::Primitive {
 public:
  explicit ProjectionGaussianBackward(
      mx::Stream stream,
      struct ProjectGaussianBackwardParameter pgbp)
      : mx::Primitive(stream), pgbp(pgbp) {};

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
    return "Template";
  }

  /** Equivalence check **/
  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  const struct ProjectGaussianBackwardParameter pgbp;
};
} // namespace my_ext