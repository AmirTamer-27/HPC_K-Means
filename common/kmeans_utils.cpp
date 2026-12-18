#include "kmeans_utils.h"

#include <algorithm>
#include <cmath>

KMeansResult runKMeans(const std::vector<unsigned char> &pixels,
                       int pixelCount,
                       int channels,
                       int k)
{
    const int maxIterations = 100;
    const double toleranceSquared = 0.01 * 0.01;

    std::vector<double> centroids;
    initCentroids(pixels, pixelCount, channels, k, centroids);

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

int closestCentroid(const unsigned char *pixel,
                    const std::vector<double> &centroids,
                    int k,
                    int channels)
{
    int closest = 0;
    double bestDistance = 0.0;

    for (int cluster = 0; cluster < k; ++cluster)
    {
        double distance = 0.0;

        for (int channel = 0; channel < channels; ++channel)
        {
            double difference =
                pixel[channel] - centroids[cluster * channels + channel];
            distance += difference * difference;
        }

        if (cluster == 0 || distance < bestDistance)
        {
            bestDistance = distance;
            closest = cluster;
        }
    }

    return closest;
}

void assignPixels(const std::vector<unsigned char> &pixels,
                  int pixelCount,
                  int channels,
                  const std::vector<double> &centroids,
                  int k,
                  std::vector<long long> &sums,
                  std::vector<long long> &counts)
{
    std::fill(sums.begin(), sums.end(), 0);
    std::fill(counts.begin(), counts.end(), 0);

    for (int pixel = 0; pixel < pixelCount; ++pixel)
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

double updateCentroids(const std::vector<long long> &sums,
                       const std::vector<long long> &counts,
                       int k,
                       int channels,
                       std::vector<double> &centroids)
{
    std::vector<double> newCentroids = centroids;
    double largestMovement = 0.0;

    for (int cluster = 0; cluster < k; ++cluster)
    {
        if (counts[cluster] == 0)
        {
            continue;
        }

        double movement = 0.0;

        for (int channel = 0; channel < channels; ++channel)
        {
            int index = cluster * channels + channel;
            double value = static_cast<double>(sums[index]) /
                           static_cast<double>(counts[cluster]);
            double difference = value - centroids[index];

            newCentroids[index] = value;
            movement += difference * difference;
        }

        if (movement > largestMovement)
        {
            largestMovement = movement;
        }
    }

    centroids.swap(newCentroids);
    return largestMovement;
}

void createSegmentedPixels(const std::vector<unsigned char> &pixels,
                           int pixelCount,
                           int channels,
                           const std::vector<double> &centroids,
                           int k,
                           std::vector<unsigned char> &output)
{
    output.resize(pixels.size());

    for (int pixel = 0; pixel < pixelCount; ++pixel)
    {
        const unsigned char *values = &pixels[pixel * channels];
        int cluster = closestCentroid(values, centroids, k, channels);

        for (int channel = 0; channel < channels; ++channel)
        {
            long long value = static_cast<long long>(std::llround(
                centroids[cluster * channels + channel]));
            value = std::max(0LL, std::min(255LL, value));
            output[pixel * channels + channel] =
                static_cast<unsigned char>(value);
        }
    }
}
void initCentroids(const std::vector<unsigned char> &pixels,
                   int pixelCount,
                   int channels,
                   int k,
                   std::vector<double> &centroids)
{
    centroids.resize(k * channels);

    for (int cluster = 0; cluster < k; ++cluster)
    {
        long long pixel = static_cast<long long>(cluster) * pixelCount / k;

        for (int channel = 0; channel < channels; ++channel)
        {
            centroids[cluster * channels + channel] =
                pixels[pixel * channels + channel];
        }
    }
}

double wcssRange(const std::vector<unsigned char> &pixels,
                 const std::vector<double> &centroids,
                 int k,
                 int channels,
                 int begin,
                 int end)
{
    double sum = 0.0;
    for (int pixel = begin; pixel < end; ++pixel)
    {
        const unsigned char *values = &pixels[pixel * channels];
        int cluster = closestCentroid(values, centroids, k, channels);

        for (int channel = 0; channel < channels; ++channel)
        {
            double diff = values[channel] - centroids[cluster * channels + channel];
            sum += diff * diff;
        }
    }
    return sum;
}

int countDistinctGray(const unsigned char *pixels, int count)
{
    bool seen[256] = {false};
    int distinct = 0;
    for (int i = 0; i < count; i++)
    {
        if (!seen[pixels[i]])
        {
            seen[pixels[i]] = true;
            distinct++;
        }
    }
    return distinct;
}
