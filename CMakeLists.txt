cmake_minimum_required(VERSION 3.27)

project(mlx_ext LANGUAGES CXX)

# ----------------------------- Setup -----------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BUILD_SHARED_LIBS "Build extensions as a shared library" ON)
option(MLX_DEV_MODE "Enable Xcode Metal editing mode" OFF)

# ----------------------------- Dependencies -----------------------------
find_package(
  Python 3.8
  COMPONENTS Interpreter Development.Module
  REQUIRED)

# nanobind
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

# MLX
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m mlx --cmake-dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE MLX_ROOT)
find_package(MLX CONFIG REQUIRED)

set(MLX_PYTHON_INCLUDE_DIR "${MLX_ROOT}/include")

# ----------------------------- C++ / Metal Sources -----------------------------

set(CPP_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/template/template.cpp
  ${CMAKE_CURRENT_LIST_DIR}/gaussian/project_gaussian.cpp
  ${CMAKE_CURRENT_LIST_DIR}/gaussian/binning_gaussian.cpp
  ${CMAKE_CURRENT_LIST_DIR}/gaussian/binning_tile.cpp
  ${CMAKE_CURRENT_LIST_DIR}/gaussian/rasterize_gaussian.cpp
  ${CMAKE_CURRENT_LIST_DIR}/gaussian/spherical_harmonics.cpp
  ${CMAKE_CURRENT_LIST_DIR}/gaussian_backward/rasterize_gaussian_backward.cpp
  ${CMAKE_CURRENT_LIST_DIR}/gaussian_backward/project_gaussian_backward.cpp
  ${CMAKE_CURRENT_LIST_DIR}/gaussian_backward/spherical_harmonics_backward.cpp
  ${CMAKE_CURRENT_LIST_DIR}/helper/helper.cpp
)

set(METAL_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/template/template.metal
  ${CMAKE_CURRENT_LIST_DIR}/template/opensplat.metal
)

# ----------------------------- Main C++ Library -----------------------------
add_library(mlx_ext ${CPP_SOURCES})

target_include_directories(mlx_ext PUBLIC
  ${CMAKE_CURRENT_LIST_DIR}
  ${MLX_PYTHON_INCLUDE_DIR}
)

target_link_libraries(mlx_ext PUBLIC mlx)

# ----------------------------- MLX_DEV_MODE: Xcode Metal Editing -----------------------------
if(MLX_DEV_MODE)
  message(STATUS "MLX_DEV_MODE=ON → Including Metal sources + Xcode settings")

  # 將 metal 檔加入 target（使其在 Xcode 中可編輯 / 可跳轉）
  target_sources(mlx_ext PRIVATE ${METAL_SOURCES})
  set_source_files_properties(
    ${METAL_SOURCES} PROPERTIES
    LANGUAGE METAL
    COMPILE_OPTIONS "-I${PROJECT_SOURCE_DIR}"
  )

  # 若使用 Xcode，設定 Metal Header Search Paths
  if(CMAKE_GENERATOR STREQUAL "Xcode")
    set(_HDRS_FOR_XCODE
      ${CMAKE_CURRENT_LIST_DIR}
      ${MLX_PYTHON_INCLUDE_DIR}
    )

    foreach(p IN LISTS _HDRS_FOR_XCODE)
      list(APPEND _HDRS_QUOTED "\"${p}\"")
    endforeach()
    list(JOIN _HDRS_QUOTED " " _HDRS_JOINED)

    set_target_properties(mlx_ext PROPERTIES
      XCODE_ATTRIBUTE_MTL_HEADER_SEARCH_PATHS "${_HDRS_JOINED}"
      XCODE_ATTRIBUTE_HEADER_SEARCH_PATHS     "${_HDRS_JOINED}"
    )
  endif()
endif()

# ----------------------------- Build metallib (for runtime) -----------------------------
if(MLX_BUILD_METAL)
  mlx_build_metallib(
    TARGET mlx_ext_metallib
    TITLE mlx_ext
    SOURCES ${METAL_SOURCES}
    INCLUDE_DIRS
      ${PROJECT_SOURCE_DIR}
      ${MLX_PYTHON_INCLUDE_DIR}
    OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  )
  add_dependencies(mlx_ext mlx_ext_metallib)

  add_custom_command(TARGET mlx_ext_metallib POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
      "${CMAKE_CURRENT_BINARY_DIR}/mlx_ext.metallib"
      "$<TARGET_FILE_DIR:_mlx_3dgs_extension>/mlx_ext.metallib"
  )

  if(MLX_DEV_MODE)
    # 將輸出的 mlx_ext.metallib 複製到 example 執行檔所在目錄
    add_custom_command(TARGET mlx_ext_metallib POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy
        "${CMAKE_CURRENT_BINARY_DIR}/mlx_ext.metallib"
        "$<TARGET_FILE_DIR:example>/mlx_ext.metallib"
    )
  endif()
endif()

# ----------------------------- Python nanobind Module -----------------------------
nanobind_add_module(
  _mlx_3dgs_extension
  NB_STATIC
  STABLE_ABI
  LTO
  NOMINSIZE
  NB_DOMAIN mlx
  ${CMAKE_CURRENT_LIST_DIR}/bindings.cpp
)

target_link_libraries(_mlx_3dgs_extension PUBLIC mlx_ext mlx)

if(BUILD_SHARED_LIBS)
  target_link_options(_mlx_3dgs_extension PUBLIC -Wl,-rpath,@loader_path)
endif()

# ----------------------------- Optional Example Executable -----------------------------
if(MLX_DEV_MODE)
  add_executable(example main.cpp)
  target_link_libraries(example PRIVATE mlx_ext mlx)
endif()