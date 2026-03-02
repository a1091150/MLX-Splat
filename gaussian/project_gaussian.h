#pragma once

#include <iostream>
#include "mlx/mlx.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace mx = mlx::core;

namespace my_ext {

struct ProjectGaussianParameter {
  float glob_scale;
  float fx, fy, cx, cy;
  int image_height, image_width;
  int tile_size;
  std::tuple<int, int, int> tile_bounds;
  float clip_thresh;
};

struct ProjectGaussianInputParameter {
  mx::array means3d, scales, quats, viewmat, projmat;
  mx::StreamOrDevice s;
  struct ProjectGaussianParameter pgp;
};

std::vector<mx::array> gaussian_test(struct ProjectGaussianInputParameter pgip);

class ProjectGaussian : public mx::Primitive {
 public:
  explicit ProjectGaussian(
      mx::Stream stream,
      struct ProjectGaussianParameter pgp)
      : mx::Primitive(stream), pgp(pgp) {};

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

  std::vector<mx::array> jvp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& tangents,
      const std::vector<int>& argnums) override;

  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;

  std::pair<std::vector<mx::array>, std::vector<int>> vmap(
      const std::vector<mx::array>& inputs,
      const std::vector<int>& axes) override;

  const char* name() const override {
    return "ProjectGaussian";
  }

  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  const struct ProjectGaussianParameter pgp;
};
} // namespace my_ext