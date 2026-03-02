#pragma once
#include <dlfcn.h>
#include <mlx/mlx.h>
#include <filesystem>
#include <iostream>
#include <sstream>

namespace my_ext {
std::string current_binary_dir();
void check_is_nan(
    std::vector<std::string> name,
    std::vector<mlx::core::array> inputs);

void save_to_npy(
    std::vector<std::string> name,
    std::vector<mlx::core::array> inputs);

unsigned num_sh_bases(const unsigned degree);
} // namespace my_ext