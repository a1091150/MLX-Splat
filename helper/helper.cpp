#include "helper.h"

namespace my_ext {
std::string current_binary_dir() {
  static std::string binary_dir = []() {
    Dl_info info;
    if (!dladdr(reinterpret_cast<void*>(&current_binary_dir), &info)) {
      throw std::runtime_error("Unable to get current binary dir.");
    }
    return std::filesystem::path(info.dli_fname).parent_path().string();
  }();
  return binary_dir;
}

void check_is_nan(
    std::vector<std::string> name,
    std::vector<mlx::core::array> inputs) {
  return;
  namespace mx = mlx::core;
  mx::eval(inputs);
  for (int i = 0; i < name.size(); i++) {
    auto input = mx::flatten(inputs[i]);
    auto has_nan = mx::isnan(input);
    auto nan = mx::sum(has_nan);
    std::cout << std::setw(20) << name[i] << " " << nan << " "
              << inputs[i].shape() << std::endl;
  }
  std::cout << std::endl;
}

void save_to_npy(
    std::vector<std::string> name,
    std::vector<mlx::core::array> inputs) {
  return;
  namespace mx = mlx::core;
  mx::eval(inputs);
  for (int i = 0; i < name.size(); i++) {
    mx::save("./result/" + name[i] + ".npy", inputs[i]);
  }
}

unsigned num_sh_bases(const unsigned degree) {
  if (degree == 0)
    return 1;
  if (degree == 1)
    return 4;
  if (degree == 2)
    return 9;
  if (degree == 3)
    return 16;
  return 25;
}
} // namespace my_ext