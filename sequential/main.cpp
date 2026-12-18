#include <climits>
#include <chrono>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "k_selection.h"
#include "kmeans_utils.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

void printUsage()
{
    std::cerr << "Usage: HPC_KMeans_Sequential.exe input output "
                 "rgb|grayscale\n"
              << "   or: HPC_KMeans_Sequential.exe input output K|auto "
                 "rgb|grayscale\n";
}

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

int main(int argc, char *argv[])
{
    if (argc != 4 && argc != 5)
    {
        printUsage();
        return 1;
    }

    const std::string inputPath = argv[1];
    const std::string outputPath = argv[2];
    const std::string kText = argc == 4 ? "auto" : argv[3];
    const std::string mode = argc == 4 ? argv[3] : argv[4];

    bool autoK = false;
    int k = 0;
    if (kText == "auto")
    {
        autoK = true;
    }
    else if (!parsePositiveInt(kText, k))
    {
        std::cerr << "Invalid K.\n";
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
        std::cerr << "Invalid mode.\n";
        printUsage();
        return 1;
    }

    int width = 0;
    int height = 0;
    int loadedChannels = 0;
    unsigned char *data = stbi_load(
        inputPath.c_str(),
        &width,
        &height,
        &loadedChannels,
        channels);

    if (data == nullptr)
    {
        std::cerr << "Could not load image: " << inputPath << "\n";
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
    const auto start = std::chrono::steady_clock::now();

    int usedK = k;
    KMeansResult finalRun;
    std::vector<double> centroids;
    SelectionResult selection;
    std::vector<KMeansResult> candidates;

    if (autoK)
    {
        int maxUsefulK = channels == 1
                             ? countDistinctGray(pixels.data(), pixelCount)
                             : pixelCount;

        KSelector selector(KSelectionConfig{});
        selection = selector.select(
            [&](int candidateK)
            {
                KMeansResult result = runKMeans(
                    pixels,
                    pixelCount,
                    channels,
                    candidateK);
                candidates.push_back(result);
                return result;
            },
            maxUsefulK);

        usedK = selection.selectedK;
        centroids = selection.centers;
        finalRun = candidates[usedK - 1];
    }
    else
    {
        finalRun = runKMeans(pixels, pixelCount, channels, k);
        centroids = finalRun.centers;
    }

    std::vector<unsigned char> output;
    createSegmentedPixels(
        pixels,
        pixelCount,
        channels,
        centroids,
        usedK,
        output);

    const auto end = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(end - start).count();

    int saveOk = stbi_write_png(
        outputPath.c_str(),
        width,
        height,
        channels,
        output.data(),
        width * channels);

    std::cout << "Image dimensions: " << width << " x " << height << "\n";
    std::cout << "Channels: " << channels << "\n";
    std::cout << "K mode: " << (autoK ? "auto" : "fixed") << "\n";
    std::cout << "K used: " << usedK << "\n";
    if (autoK)
    {
        std::cout << "K-selection reason: "
                  << toString(selection.reason) << "\n";
    }
    std::cout << "Completed iterations: " << finalRun.iterations << "\n";
    std::cout << "Converged: "
              << (finalRun.converged ? "yes" : "no") << "\n";
    std::cout << "Execution time: " << seconds << " seconds\n";
    std::cout << "Output image path: " << outputPath << "\n";

    if (!saveOk)
    {
        std::cerr << "Could not save output image: " << outputPath << "\n";
        return 1;
    }

    return 0;
}
