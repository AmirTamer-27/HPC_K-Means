#include <vector>

#include "config.h"
#include "k_selection.h"
#include "kmeans_utils.h"

KMeansResult runKMeans(const std::vector<unsigned char> &pixels,
                       int pixelCount,
                       int channels,
                       int k);

SelectionResult selectK(const std::vector<unsigned char> &pixels,
                        int pixelCount,
                        int channels)
{
    int maxUsefulK = pixelCount;
    if (channels == 1)
    {
        maxUsefulK = countDistinctGray(pixels.data(), pixelCount);
    }

    KSelectionConfig config;
    KSelector selector(config);

    return selector.select(
        [&](int k)
        { return runKMeans(pixels, pixelCount, channels, k); },
        maxUsefulK);
}
