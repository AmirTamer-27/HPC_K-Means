#pragma once

#include <vector>

int closestCentroid(const unsigned char *pixel,
                    const std::vector<double> &centroids,
                    int k,
                    int channels);

void assignPixels(const std::vector<unsigned char> &pixels,
                  int pixelCount,
                  int channels,
                  const std::vector<double> &centroids,
                  int k,
                  std::vector<long long> &sums,
                  std::vector<long long> &counts);

double updateCentroids(const std::vector<long long> &sums,
                       const std::vector<long long> &counts,
                       int k,
                       int channels,
                       std::vector<double> &centroids);

void createSegmentedPixels(const std::vector<unsigned char> &pixels,
                           int pixelCount,
                           int channels,
                           const std::vector<double> &centroids,
                           int k,
                           std::vector<unsigned char> &output);
struct KMeansResult
{
    int k = 0;
    int dims = 1;
    std::vector<double> centers;
    std::vector<int> labels;
    double wcss = -1.0;
    int iterations = 0;
    bool converged = false;
};

double wcssRange(const unsigned char *pixels,
                 const int *labels,
                 const double *centers,
                 int dims,
                 int begin,
                 int end);

int countDistinctGray(const unsigned char *pixels, int count);
