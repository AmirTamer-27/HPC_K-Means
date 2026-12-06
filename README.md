# HPC Project #5 — MPI K-Means Image Segmentation

This repository follows the original project layout. The MPI version is implemented first; the OpenMP and sequential folders are left unchanged.

## Layout

- `common/`: reusable K-Means functions.
- `mpi/main.cpp`: MPI initialization, image I/O, distribution, reductions, gathering, and timing.
- `openmp/main.cpp`: reserved for the OpenMP version.
- `sequential/main.cpp`: reserved for the sequential version.
- `third_party/`: STB Image headers.
- `images/input/`: input images.
- `images/output/`: generated PNG files.
- `benchmarks/`: benchmark results.
- `report/`: report files and screenshots.

## Visual Studio

Open `HPC_K-Means.sln` in Visual Studio 2022. The solution contains the MPI project and shows the shared code, MPI code, and STB headers in Solution Explorer.

The project is configured for `Debug | x64` and `Release | x64` and Microsoft MPI. It expects the usual MS-MPI SDK paths:

```text
C:\Program Files (x86)\Microsoft SDKs\MPI\Include
C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64
```

The project links with `msmpi.lib`.

## MPI implementation

The reusable K-Means functions are in `common/kmeans_utils.cpp` and declared in `common/kmeans_utils.h`:

- `assignPixels()` assigns local pixels and calculates local sums and counts.
- `updateCentroids()` calculates new centroids and returns the largest squared movement.
- `createSegmentedPixels()` replaces pixels with their final centroid values.

`mpi/main.cpp` calls these functions. It supports RGB and grayscale images, fixed user-supplied `K`, dynamic image dimensions, dynamic process counts, uneven pixel distribution, empty clusters, and a maximum of 100 iterations.

## Command line

RGB:

```cmd
mpiexec -n 4 Debug\HPC_K-Means.exe images\input\input.jpg images\output\output.png 5 rgb
```

Grayscale:

```cmd
mpiexec -n 4 Debug\HPC_K-Means.exe images\input\input.jpg images\output\output.png 5 grayscale
```

The input image is loaded with STB Image and the result is saved as PNG with STB Image Write.
