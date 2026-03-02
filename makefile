PYTHON := $(shell which python)

all:
	cmake -B build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$(PYTHON) -DCMAKE_GENERATOR=Xcode -DMLX_DEV_MODE=ON
# 	cmake -B build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$(PYTHON) -DCMAKE_GENERATOR=Xcode -DMLX_DEV_MODE=OFF

	cmake --build build
# 	./build/Debug/example