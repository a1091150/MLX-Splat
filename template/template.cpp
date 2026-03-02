#include "template.h"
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

std::vector<mx::array> template_test(const mx::array& x) {
  auto stream = mx::Device::gpu;
  auto prim = std::make_shared<Template>(to_stream(stream), 256, 256, 16);
  auto output_shapes = std::vector<mx::Shape>{x.shape()};
  auto output_type = std::vector<mx::Dtype>(output_shapes.size(), x.dtype());
  auto ret = mx::array::make_arrays(output_shapes, output_type, prim, {x});
  return ret;
}

#ifdef _METAL_
void Template::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
}
#else
void Template::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& out) {
  throw std::runtime_error("BinningTile has no GPU implementation.");
}
#endif

std::vector<mx::array> Template::jvp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& tangents,
    const std::vector<int>& argnums) {
  throw std::runtime_error("Not Supported");
}

/** The vector-Jacobian product. */
std::vector<mx::array> Template::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>&) {
  throw std::runtime_error("Not Supported");
}

void Template::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  // Do nothing
}

std::pair<std::vector<mx::array>, std::vector<int>> Template::vmap(
    const std::vector<mx::array>& inputs,
    const std::vector<int>& axes) {
  throw std::runtime_error("No vmap implementation.");
}

bool Template::is_equivalent(const Primitive& other) const {
  return false;
}
} // namespace my_ext