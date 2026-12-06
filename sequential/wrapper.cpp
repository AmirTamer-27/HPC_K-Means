#include <vector>

#include "kmeans_utils.h"

KMeansResult runKMeans(const std::vector<unsigned char> &pixels,
                       int pixelCount,
                       int channels,
                       int k)
{
    const int maxIterations = 100;
    const double toleranceSquared = 0.01 * 0.01;

    std::vector<double> centroids(k * channels);
    for (int cluster = 0; cluster < k; ++cluster)
    {
        long long pixel = static_cast<long long>(cluster) * pixelCount / k;

        for (int channel = 0; channel < channels; ++channel)
        {
            centroids[cluster * channels + channel] =
                pixels[pixel * channels + channel];
        }
    }

    std::vector<long long> sums(k * channels);
    std::vector<long long> counts(k);

    int iterations = 0;
    bool converged = false;

    for (int iteration = 0; iteration < maxIterations; ++iteration)
    {
        assignPixels(pixels, pixelCount, channels, centroids, k, sums, counts);

        double largestMovement =
            updateCentroids(sums, counts, k, channels, centroids);

        iterations = iteration + 1;

        if (largestMovement <= toleranceSquared)
        {
            converged = true;
            break;
        }
    }

    KMeansResult result;
    result.k = k;
    result.dims = channels;
    result.centers = centroids;
    result.wcss = wcssRange(pixels, centroids, k, channels, 0, pixelCount);
    result.iterations = iterations;
    result.converged = converged;
    return result;
}
