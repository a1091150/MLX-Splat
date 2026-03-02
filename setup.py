from setuptools import setup
from mlx import extension
import os
import shutil

PACKAGE_NAME = "mlx_3dgs_extensions"

if __name__ == "__main__":
    # Copy artifacts before install
    # copy_built_artifacts()
    print("!!!Start to build!!!")
    setup(
        name=PACKAGE_NAME,
        version="0.0.1",
        description="MLX 3DGS Forward",
        ext_modules=[
            extension.CMakeExtension(f"{PACKAGE_NAME}._mlx_3dgs_extension")
        ],
        cmdclass={"build_ext": extension.CMakeBuild},
        packages=[PACKAGE_NAME],
        package_data={
            PACKAGE_NAME: ["*.so", "*.dylib", "*.metallib"]
        },
        include_package_data=True,
        zip_safe=False,
        python_requires=">=3.8",
    )