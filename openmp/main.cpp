    // OpenMP K-Means image segmentation.
// g++ build: g++ -O2 -fopenmp -std=c++17 -I common -I third_party openmp/main.cpp openmp/wrapper.cpp common/kmeans_utils.cpp common/k_selection.cpp -o HPC_KMeans_OpenMP.exe
//
// Usage: HPC_KMeans_OpenMP.exe <input> <output> <K|auto> <rgb|grayscale> <threads>

#include <omp.h>

#include <climits>
#include <cstdio>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "config.h"
#include "k_selection.h"
#include "kmeans_openmp.h"
#include "kmeans_utils.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace
{
void printUsage()
{
    std::cerr << "Usage: HPC_KMeans_OpenMP.exe <input> <output> <K|auto> "
                 "<rgb|grayscale> <threads>\n"
              << "  K        positive integer, or auto (elbow method)\n"
              << "  threads  positive integer (OpenMP thread count)\n";
}

// Whole-string positive integer parse. Returns false on any junk or overflow.
bool parsePositiveInt(const std::string &text, int &value)
{
    try
    {
        std::size_t end = 0;
        value = std::stoi(text, &end);
        return end == text.size() && value > 0;
    }
    catch (const std::exception &)
    {
        return false;
    }
}

void printCentroids(const std::vector<double> &centroids, int k, int channels)
{
    std::cout << "Final centroids:\n";
    for (int cluster = 0; cluster < k; ++cluster)
    {
        std::cout << "  " << cluster << ":";
        for (int channel = 0; channel < channels; ++channel)
        {
            std::printf(" %.4f", centroids[cluster * channels + channel]);
        }
        std::cout << "\n";
    }
}
} // namespace

int main(int argc, char *argv[])
{
    if (argc != 6)
    {
        printUsage();
        return 1;
    }

    const std::string inputPath = argv[1];
    const std::string outputPath = argv[2];
    const std::string kText = argv[3];
    const std::string mode = argv[4];
    const std::string threadsText = argv[5];

    bool autoK = false;
    int k = 0;
    if (kText == "auto")
    {
        autoK = true;
    }
    else if (!parsePositiveInt(kText, k))
    {
        std::cerr << "Invalid K: '" << kText
                  << "'. Expected a positive integer or 'auto'.\n";
        printUsage();
        return 1;
    }

    int channels = 0;
    if (mode == "rgb")
    {
        channels = 3;
    }
    else if (mode == "grayscale")
    {
        channels = 1;
    }
    else
    {
        std::cerr << "Invalid mode: '" << mode
                  << "'. Expected 'rgb' or 'grayscale'.\n";
        printUsage();
        return 1;
    }

    int requestedThreads = 0;
    if (!parsePositiveInt(threadsText, requestedThreads))
    {
        std::cerr << "Invalid thread count: '" << threadsText
                  << "'. Expected an integer >= 1.\n";
        printUsage();
        return 1;
    }

    // ---- Load image (not timed) ----
    int width = 0;
    int height = 0;
    int loadedChannels = 0;
    unsigned char *data = stbi_load(inputPath.c_str(), &width, &height,
                                    &loadedChannels, channels);
    if (data == nullptr)
    {
        std::cerr << "Could not load image: " << inputPath;
        const char *reason = stbi_failure_reason();
        if (reason != nullptr)
        {
            std::cerr << " (" << reason << ")";
        }
        std::cerr << "\n";
        return 1;
    }

    long long pixelCount64 = static_cast<long long>(width) * height;
    long long valueCount64 = pixelCount64 * channels;
    if (width <= 0 || height <= 0 || pixelCount64 > INT_MAX ||
        valueCount64 > INT_MAX || (!autoK && k > INT_MAX / channels))
    {
        std::cerr << "The image or K is too large.\n";
        stbi_image_free(data);
        return 1;
    }

    std::vector<unsigned char> pixels(data, data + valueCount64);
    stbi_image_free(data);
    const int pixelCount = static_cast<int>(pixelCount64);

    // ---- Threads: set once, before any clustering ----
    omp_set_dynamic(0);
    omp_set_num_threads(requestedThreads);
    int actualThreads = 0;
#pragma omp parallel
    {
        if (omp_get_thread_num() == 0)
        {
            actualThreads = omp_get_num_threads();
        }
    }

    // ---- Clustering ----
    const double totalStart = omp_get_wtime();

    int usedK = 0;
    std::vector<double> centroids;
    KMeansResult finalRun;
    double clusteringSeconds = 0.0;
    double selectionSeconds = 0.0;
    SelectionResult selection;
    std::vector<KMeansResult> candidates;

    if (autoK)
    {
        const int maxUsefulK =
            (channels == 1) ? countDistinctGray(pixels.data(), pixelCount)
                            : pixelCount;

        const double selectionStart = omp_get_wtime();
        try
        {
            selection = KSelector(KSelectionConfig{}).select(
                [&](int candidateK)
                {
                    KMeansResult r = runKMeansOpenMP(pixels, pixelCount,
                                                     channels, candidateK);
                    candidates.push_back(r);
                    return r;
                },
                maxUsefulK);
        }
        catch (const std::exception &error)
        {
            std::cerr << "K selection failed: " << error.what() << "\n";
            return 1;
        }
        selectionSeconds = omp_get_wtime() - selectionStart;

        // No rerun: use the selected candidate's centers directly.
        usedK = selection.selectedK;
        centroids = selection.centers;
        finalRun = candidates[usedK - 1];
    }
    else
    {
        const double clusteringStart = omp_get_wtime();
        finalRun = runKMeansOpenMP(pixels, pixelCount, channels, k);
        clusteringSeconds = omp_get_wtime() - clusteringStart;

        usedK = k;
        centroids = finalRun.centers;
    }

    // ---- Final segmentation ----
    const double segmentationStart = omp_get_wtime();
    std::vector<unsigned char> output;
    createSegmentedPixelsOpenMP(pixels, pixelCount, channels, centroids,
                                usedK, output);
    const double segmentationSeconds = omp_get_wtime() - segmentationStart;

    const double totalSeconds = omp_get_wtime() - totalStart;

    // ---- Save (not timed) ----
    int saveOk = stbi_write_png(outputPath.c_str(), width, height, channels,
                                output.data(), width * channels);

    // ---- Report ----
    std::cout << "Image dimensions: " << width << " x " << height << " ("
              << pixelCount << " pixels)\n";
    std::cout << "Channels: " << channels << " (" << mode << ")\n";
    std::cout << "OpenMP threads: requested " << requestedThreads
              << ", actual " << actualThreads << "\n";
    std::cout << "K mode: " << (autoK ? "auto (elbow)" : "manual") << "\n";

    if (autoK)
    {
        std::cout << "Selected K: " << selection.selectedK << " (reason: "
                  << toString(selection.reason) << ")\n";
        std::cout << "Candidates:\n";
        std::printf("  %4s %20s %10s %12s %6s %9s\n", "K", "WCSS", "gap",
                    "time (ms)", "iters", "converged");
        for (std::size_t i = 0; i < selection.ks.size(); ++i)
        {
            std::printf("  %4d %20.4f %10.4f %12.3f %6d %9s%s\n",
                        selection.ks[i], selection.wcss[i], selection.gaps[i],
                        selection.candidateMs[i], candidates[i].iterations,
                        candidates[i].converged ? "yes" : "no",
                        selection.ks[i] == selection.selectedK ? "  <-" : "");
        }
        for (std::size_t i = 0; i + 1 < selection.ks.size(); ++i)
        {
            if (selection.wcss[i + 1] > selection.wcss[i])
            {
                std::cout << "Warning: WCSS rises from K=" << selection.ks[i]
                          << " to K=" << selection.ks[i + 1] << " ("
                          << selection.wcss[i] << " -> "
                          << selection.wcss[i + 1]
                          << "); K-Means found a worse local minimum.\n";
            }
        }
    }

    std::cout << "K used: " << usedK << "\n";
    std::cout << "Completed iterations: " << finalRun.iterations << "\n";
    std::cout << "Converged: " << (finalRun.converged ? "yes" : "no") << "\n";
    printCentroids(centroids, usedK, channels);
    std::printf("WCSS: %.4f\n", finalRun.wcss);

    std::cout << "Timing (excludes image load/save):\n";
    if (autoK)
    {
        std::printf("  K selection (%d candidates): %.6f s\n",
                    static_cast<int>(selection.ks.size()), selectionSeconds);
    }
    else
    {
        std::printf("  Clustering:                  %.6f s\n",
                    clusteringSeconds);
    }
    std::printf("  Final segmentation:          %.6f s\n", segmentationSeconds);
    std::printf("  Total:                       %.6f s\n", totalSeconds);

    if (!saveOk)
    {
        std::cerr << "Could not save output image: " << outputPath << "\n";
        return 1;
    }
    std::cout << "Output image path: " << outputPath << "\n";
    return 0;
}
