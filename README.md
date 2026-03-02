# MLX Splat

This project uses MLX and heavily uses [OpenSplat](https://github.com/pierotofy/OpenSplat) as reference. Currently, it is still under development.

This project let you **train** gaussian splatting and output `spz`, `ply` and model parameter. Please refer to `main.ipynb`, `main2.ipynb`, `main_banana.ipynb`.

Really big thanks to OpenSplat, the only open source project contains metal shading code, solve my shading code problem.

## Installation

1. Install Xcode and commnad tool via Mac App Store
2. Install Cmake tool kit via homebrew
3. Install Python virtual enviroment(This project uses Conda).
4. Install Python library.

```bash
pip install opencv-python mlx nanobind spz numpy open3d pillow
pip install .
```

## Project Goal
This project's ultimate goal is capturing point cloud, running 3DGS Gaussian Splatting training on device, and visualize. 
Now, the project only contains training code on Mac.

## Project Structure

Project structure has these parts:
- `gaussian`, `gaussian_backward`, `template` and `help` directories contain custom extension and functions in MLX C++.
- `CMakeLists.txt`, `makefile`:
    - Use `makefile` to build XCode project, The autocomplete and debug information of Metal shading code are only available on XCode. 
- `main.ipynb`, `main2.ipynb`, `main_banana.ipynb` training code:
    - OpenSplat has three demonstrations, `main.ipynb` and `main2.ipynb` train on single red and blue image. `main_banana.ipynb` uses [banana dataset](https://github.com/pierotofy/OpenSplat?tab=readme-ov-file#run) (nerfstudio-like dataset).
- `setup.py`, `pyproject.toml`, `binding.cpp`, `CMakeLists.txt`, `binding.cpp`:
    - files to setup nanobind.

## Datasets

- [banana dataset](https://github.com/pierotofy/OpenSplat?tab=readme-ov-file#run) from OpenSplat
- [3d Scanner App on App Store](https://apps.apple.com/tw/app/3d-scanner-app/id1419913995)
    1. Use Apple device with a LiDAR sensor. iPhone or iPad with three cameras usually have a LiDAR sensor.
    2. Open the app and select "Point Cloud" mode.
    3. Record point cloud in landscape right mode(the frontend camera is on the left of screen).
    4. Save the record.
    5. Click the "Share" button and "All Data" to export, then airdrop to Mac. 
    6. The exported directory should contains `points.ply`, `frame_XXXXX.json`s and `frame_XXXXX.jpg`s.

## How to Use and Train
### Training on Python
- `main.ipynb` and `main2.ipynb` are sample files to train on single test image. Difference between `main.ipynb` and `main2.ipynb` is that `main.ipynb` uses RGB(`rgbs`) and `main2.ipynb` uses spherical harmonics(`features_dc` and `features_rest`) to train.
- `main_banana.ipynb` uses banana datasets from OpenSplats or your captured data. 
    1. Change the path to you dataset's directory under `load_dataset_3d_scannar_aligned` and `load_dataset` function.
    2. Change `train_num_steps` parameter depends on the number of capture images, usually each image needs 200 steps.
    3. Comment and uncomment the code to use one of them.
    - `transforms_json, points, image_paths, translation, means_scale = load_dataset()`
    - `transforms_json, points, image_paths, translation, means_scale = load_dataset_3d_scannar_aligned()`
    4. Train!
    5. Use online tool to view `final.spz` or `final.ply`.