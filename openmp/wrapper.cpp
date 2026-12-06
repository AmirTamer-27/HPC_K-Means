#include "kmeans_openmp.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "kmeans_utils.h"

namespace
{
// Contiguous static split of [0, pixelCount) into teamSize ranges.
// Ranges may be empty when pixelCount < teamSize.
void threadRange(int pixelCount, int thread, int teamSize, int &begin, int &end)
{
    begin = static_cast<int>(static_cast<long long>(pixelCount) * thread / teamSize);
    end = static_cast<int>(static_cast<long long>(pixelCount) * (thread + 1) / teamSize);
}

// Assignment step for one thread's range into that thread's private arrays.
void accumulateRange(const std::vector<unsigned char> &pixels,
                     int channels,
                     const std::vector<double> &centroids,
                     int k,
                     int begin,
                     int end,
                     std::vector<long long> &sums,
                     std::vector<long long> &counts)
{
    std::fill(sums.begin(), sums.end(), 0);
    std::fill(counts.begin(), counts.end(), 0);

    for (int pixel = begin; pixel < end; ++pixel)
    {
        const unsigned char *values = &pixels[pixel * channels];
        int cluster = closestCentroid(values, centroids, k, channels);

        ++counts[cluster];

        for (int channel = 0; channel < channels; ++channel)
        {
            sums[cluster * channels + channel] += values[channel];
        }
    }
}
} // namespace

KMeansResult runKMeansOpenMP(const std::vector<unsigned char> &pixels,
                             int pixelCount,
                             int channels,
                             int k)
{
    const int maxIterations = 100;
    const double toleranceSquared = 0.01 * 0.01;
    const int values = k * channels;

    std::vector<double> centroids;
    initCentroids(pixels, pixelCount, channels, k, centroids);

    // One private sums/counts pair per possible thread. Each thread sizes its
    // own pair inside the region, so the buffers are separate heap blocks.
    const int maxThreads = omp_get_max_threads();
    std::vector<std::vector<long long>> threadSums(maxThreads);
    std::vector<std::vector<long long>> threadCounts(maxThreads);

    std::vector<long long> sums(values);
    std::vector<long long> counts(k);

    int iterations = 0;
    bool converged = false;

    for (int iteration = 0; iteration < maxIterations; ++iteration)
    {
        int teamSize = 1;

#pragma omp parallel
        {
            int thread = omp_get_thread_num();
            int team = omp_get_num_threads();
            if (thread == 0)
            {
                teamSize = team;
            }

            std::vector<long long> &mySums = threadSums[thread];
            std::vector<long long> &myCounts = threadCounts[thread];
            mySums.resize(values);
            myCounts.resize(k);

            int begin = 0;
            int end = 0;
            threadRange(pixelCount, thread, team, begin, end);
            accumulateRange(pixels, channels, centroids, k, begin, end,
                            mySums, myCounts);
        }

        // Integer merge: the result does not depend on the thread count.
        std::fill(sums.begin(), sums.end(), 0);
        std::fill(counts.begin(), counts.end(), 0);
        for (int thread = 0; thread < teamSize; ++thread)
        {
            for (int i = 0; i < values; ++i)
            {
                sums[i] += threadSums[thread][i];
            }
            for (int cluster = 0; cluster < k; ++cluster)
            {
                counts[cluster] += threadCounts[thread][cluster];
            }
        }

        double largestMovement =
            updateCentroids(sums, counts, k, channels, centroids);

        iterations = iteration + 1;

        if (largestMovement <= toleranceSquared)
        {
            converged = true;
            break;
        }
    }

    double total = 0.0;

#pragma omp parallel reduction(+ : total)
    {
        int begin = 0;
        int end = 0;
        threadRange(pixelCount, omp_get_thread_num(), omp_get_num_threads(),
                    begin, end);
        total += wcssRange(pixels, centroids, k, channels, begin, end);
    }

    KMeansResult result;
    result.k = k;
    result.dims = channels;
    result.centers = centroids;
    result.wcss = total < 0.0 ? 0.0 : total;
    result.iterations = iterations;
    result.converged = converged;
    return result;
}

void createSegmentedPixelsOpenMP(const std::vector<unsigned char> &pixels,
                                 int pixelCount,
                                 int channels,
                                 const std::vector<double> &centroids,
                                 int k,
                                 std::vector<unsigned char> &output)
{
    output.resize(pixels.size());

    // Same rounding as createSegmentedPixels(): llround, then clamp to 0..255.
    // Done once per centroid value instead of once per pixel.
    std::vector<unsigned char> palette(k * channels);
    for (int i = 0; i < k * channels; ++i)
    {
        long long value = static_cast<long long>(std::llround(centroids[i]));
        value = std::max(0LL, std::min(255LL, value));
        palette[i] = static_cast<unsigned char>(value);
    }

#pragma omp parallel
    {
        int begin = 0;
        int end = 0;
        threadRange(pixelCount, omp_get_thread_num(), omp_get_num_threads(),
                    begin, end);

        for (int pixel = begin; pixel < end; ++pixel)
        {
            const unsigned char *values = &pixels[pixel * channels];
            int cluster = closestCentroid(values, centroids, k, channels);

            for (int channel = 0; channel < channels; ++channel)
            {
                output[pixel * channels + channel] =
                    palette[cluster * channels + channel];
            }
        }
    }
}
