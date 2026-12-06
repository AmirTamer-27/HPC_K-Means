# HPC Project #5 — Parallel Image Segmentation Using K-Means

CSE421 — Sequential, OpenMP and MPI implementations of 1D (grayscale) K-Means, with RGB and automatic-K bonuses.

## Layout
- `common/` shared code: image I/O, K-Means math, config, automatic-K rule
- `sequential/`, `openmp/`, `mpi/` one `main.cpp` per backend
- `third_party/` put `stb_image.h` and `stb_image_write.h` here
- `images/input`, `images/output` test images and PNG results
- `tests/` correctness tests
- `benchmarks/results.csv` timing results (header only for now)
- `report/` report and screenshots

## Build and run
TODO: document compiler flags, dependencies (Visual Studio, OpenMP, MS-MPI) and commands.
