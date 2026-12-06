#pragma once

#include <vector>

int closestCentroid(const unsigned char* pixel,
                    const std::vector<double>& centroids,
                    int k,
                    int channels);

void assignPixels(const std::vector<unsigned char>& pixels,
                  int pixelCount,
                  int channels,
                  const std::vector<double>& centroids,
                  int k,
                  std::vector<long long>& sums,
                  std::vector<long long>& counts);

double updateCentroids(const std::vector<long long>& sums,
                       const std::vector<long long>& counts,
                       int k,
                       int channels,
                       std::vector<double>& centroids);

void createSegmentedPixels(const std::vector<unsigned char>& pixels,
                           int pixelCount,
                           int channels,
                           const std::vector<double>& centroids,
                           int k,
                           std::vector<unsigned char>& output);
