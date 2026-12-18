# HPC Project #5 — Parallel K-Means Image Segmentation

This repository follows the original project layout. The sequential, OpenMP, and MPI backends all use the shared K-Means code in `common/`.

## Layout

- `common/`: reusable K-Means functions.
- `mpi/main.cpp`: MPI initialization, image I/O, distribution, reductions, gathering, and timing.
- `openmp/`: OpenMP version (`main.cpp` CLI, `wrapper.cpp` parallel K-Means). See [OpenMP implementation](#openmp-implementation).
- `sequential/main.cpp`: sequential version, the baseline for comparisons.
- `third_party/`: STB Image headers.
- `images/input/`: input images.
- `images/output/`: generated PNG files.
- `benchmarks/`: benchmark results (`results.csv`).
- `tests/`: OpenMP/sequential equivalence test.
- `report/`: report files and screenshots.

## Visual Studio

Open `HPC_K-Means.sln` in Visual Studio 2022. The solution contains three projects: `HPC_K-Means` (MPI), `HPC_KMeans_OpenMP` and `HPC_KMeans_Sequential`.

The MPI project is configured for `Debug | x64` and `Release | x64` and Microsoft MPI. It expects the usual MS-MPI SDK paths:

```text
C:\Program Files (x86)\Microsoft SDKs\MPI\Include
C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64
```

The project links with `msmpi.lib`.

## Sequential implementation

Build the `HPC_KMeans_Sequential` project. No MPI or OpenMP is needed.

```text
HPC_KMeans_Sequential.exe <input> <output> <rgb|grayscale>
HPC_KMeans_Sequential.exe <input> <output> <K|auto> <rgb|grayscale>
```

Omitting `K`, or passing `auto`, selects K with the elbow method.

## MPI implementation

The shared K-Means code is in `common/kmeans_utils.cpp` and declared in `common/kmeans_utils.h`:

- `runKMeans()` is the shared sequential K-Means loop.
- `initCentroids()` chooses the deterministic starting centroids.
- `closestCentroid()` calculates the squared Euclidean distance.
- `assignPixels()` assigns local pixels and calculates local sums and counts.
- `updateCentroids()` calculates new centroids and returns the largest squared movement.
- `createSegmentedPixels()` replaces pixels with their final centroid values.

`sequential/wrapper.cpp` now only includes the common header; the implementation is in `common/`.
`openmp/wrapper.cpp` uses the same common initialization, distance, centroid-update, and segmentation functions while parallelizing its local work.
`mpi/main.cpp` uses the same common pixel assignment, centroid initialization, centroid update, and segmentation functions around its MPI scatter, reductions, and gather.

## Command line

MPI uses automatic K-selection when K is omitted:

```cmd
mpiexec -n 4 Debug\HPC_K-Means.exe images\input\input.jpg images\output\output.png rgb
```

Grayscale:

```cmd
mpiexec -n 4 Debug\HPC_K-Means.exe images\input\input.jpg images\output\output.png grayscale
```

Fixed K is still available by providing an integer:

```cmd
mpiexec -n 4 Debug\HPC_K-Means.exe images\input\input.jpg images\output\output.png 5 rgb
```

Every MPI process runs the same candidate K values. The local cluster sums,
counts, and WCSS are combined with `MPI_Allreduce`, so every process selects
the same K and final centroids.

The input image is loaded with STB Image and the result is saved as PNG with STB Image Write.

## OpenMP implementation

`openmp/wrapper.cpp` provides `runKMeansOpenMP()`, which uses the same math as the sequential `runKMeans()` and the shared functions in `common/`. Each thread takes a contiguous range of pixels and keeps private 64-bit sums and counts. These are merged and `updateCentroids()` is called once per iteration. Because the sums are integers, the centroids and the output image are identical to the sequential version for any thread count. WCSS can differ only in the last digits, because thread partial sums are added in a different order.

### Build

In Visual Studio, build the `HPC_KMeans_OpenMP` project in `HPC_K-Means.sln` (`Debug | x64` or `Release | x64`, OpenMP enabled, no MPI needed). The exe is written to `Debug\openmp\` or `Release\openmp\`.

With g++:

```sh
g++ -O2 -fopenmp -std=c++17 -I common -I third_party openmp/main.cpp openmp/wrapper.cpp common/kmeans_utils.cpp common/k_selection.cpp -o HPC_KMeans_OpenMP.exe
```

### Command line

```text
HPC_KMeans_OpenMP.exe <input> <output> <K|auto> <rgb|grayscale> <threads>
```

- `K`: a positive integer, or `auto` to pick K with the elbow method (K = 1..10). It cannot be omitted.
- `threads`: OpenMP thread count, at least 1.

Examples:

```cmd
Release\openmp\HPC_KMeans_OpenMP.exe images\input\bsds500_175083.jpg images\output\bsds_k5.png 5 rgb 4
Release\openmp\HPC_KMeans_OpenMP.exe images\input\bsds500_175083.jpg images\output\bsds_auto.png auto grayscale 8
```

The program prints the image size, requested and actual threads, K, iterations, convergence, centroids and WCSS. In `auto` mode it also prints a per-K table (WCSS, elbow gap, time, iterations). Timings are reported separately for clustering or K selection, final segmentation, and the total. Image load and save are not included.

### Equivalence test

`tests/test_openmp_equivalence.cpp` checks the OpenMP wrapper against the sequential one on synthetic images with 1, 2, 3, 4 and 8 threads. It compares centers, iterations, segmented pixels, WCSS and the selected K:

```sh
g++ -O2 -fopenmp -std=c++17 -I common -I openmp tests/test_openmp_equivalence.cpp sequential/wrapper.cpp openmp/wrapper.cpp common/kmeans_utils.cpp common/k_selection.cpp -o test_openmp_equivalence
```

With MSVC, compile the two `wrapper.cpp` files to different object names (for example `/Fo` per file), because both would otherwise become `wrapper.obj`.
