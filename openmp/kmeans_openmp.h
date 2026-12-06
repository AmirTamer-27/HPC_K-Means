#pragma once

#include <vector>

#include "kmeans_utils.h"

// OpenMP K-Means for one K. Same math as the sequential runKMeans():
// initCentroids, at most 100 iterations of assign + updateCentroids, stop when
// the largest squared centroid movement is <= 0.01 * 0.01, then WCSS.
// Uses the thread count set by omp_set_num_threads() in the caller.
KMeansResult runKMeansOpenMP(const std::vector<unsigned char> &pixels,
                             int pixelCount,
                             int channels,
                             int k);

// Parallel version of createSegmentedPixels(): byte-identical output.
// Each thread writes only its own contiguous pixel range.
void createSegmentedPixelsOpenMP(const std::vector<unsigned char> &pixels,
                                 int pixelCount,
                                 int channels,
                                 const std::vector<double> &centroids,
                                 int k,
                                 std::vector<unsigned char> &output);
