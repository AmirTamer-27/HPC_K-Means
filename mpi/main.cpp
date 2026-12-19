
#include <mpi.h>

#include <climits>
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

KMeansResult runMpiKMeans(
    const std::vector<unsigned char> &image,
    const std::vector<unsigned char> &localPixels,
    int totalPixels,
    int localPixelsCount,
    int channels,
    int k,
    int rank)
{
    std::vector<double> centroids(k * channels);

    if (rank == 0)
    {
        initCentroids(image, totalPixels, channels, k, centroids);
    }

    // Rank 0 picks the starting centers, then shares them with everyone.
    MPI_Bcast(centroids.data(), k * channels, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    std::vector<long long> localSums(k * channels);
    std::vector<long long> globalSums(k * channels);
    std::vector<long long> localCounts(k);
    std::vector<long long> globalCounts(k);

    const int maxIterations = 100;
    const double toleranceSquared = 0.01 * 0.01;
    int iterations = 0;
    bool converged = false;

    for (int iteration = 0; iteration < maxIterations; ++iteration)
    {
        // Each rank only works on its own pixels.
        assignPixels(
            localPixels,
            localPixelsCount,
            channels,
            centroids,
            k,
            localSums,
            localCounts);

        // Add up the partial sums and counts from all ranks.
        MPI_Allreduce(
            localSums.data(),
            globalSums.data(),
            k * channels,
            MPI_LONG_LONG_INT,
            MPI_SUM,
            MPI_COMM_WORLD);

        MPI_Allreduce(
            localCounts.data(),
            globalCounts.data(),
            k,
            MPI_LONG_LONG_INT,
            MPI_SUM,
            MPI_COMM_WORLD);

        // Everyone now has the same totals, so the updated centers will match.
        double largestMovement = updateCentroids(
            globalSums,
            globalCounts,
            k,
            channels,
            centroids);

        iterations = iteration + 1;

        if (largestMovement <= toleranceSquared)
        {
            converged = true;
            break;
        }
    }

    // Each process computes its part of WCSS before we add them together.
    double localWcss =
        wcssRange(localPixels, centroids, k, channels, 0, localPixelsCount);
    double globalWcss = 0.0;

    MPI_Allreduce(
        &localWcss,
        &globalWcss,
        1,
        MPI_DOUBLE,
        MPI_SUM,
        MPI_COMM_WORLD);

    KMeansResult result;
    result.k = k;
    result.dims = channels;
    result.centers = centroids;
    result.wcss = globalWcss;
    result.iterations = iterations;
    result.converged = converged;
    return result;
}

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    int rank = 0;
    int processCount = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processCount);

    int ok = 1;
    int width = 0;
    int height = 0;
    int channels = 0;
    int k = 0;
    int autoK = 0;
    std::string outputPath;
    std::vector<unsigned char> image;

    if (rank == 0)
    {
        if (argc != 4 && argc != 5)
        {
            std::cerr << "Usage: kmeans_mpi.exe input output "
                         "rgb|grayscale\n"
                      << "   or: kmeans_mpi.exe input output K|auto "
                         "rgb|grayscale\n";
            ok = 0;
        }
        else
        {
            std::string inputPath = argv[1];
            outputPath = argv[2];

            std::string kText = argc == 4 ? "auto" : argv[3];
            if (kText == "auto")
            {
                autoK = 1;
            }
            else
            {
                try
                {
                    std::size_t end = 0;
                    k = std::stoi(kText, &end);
                    if (end != kText.size() || k <= 0)
                    {
                        ok = 0;
                    }
                }
                catch (const std::exception&)
                {
                    ok = 0;
                }
            }

            std::string mode = argc == 4 ? argv[3] : argv[4];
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
                ok = 0;
            }

            if (!ok)
            {
                std::cerr << "Invalid arguments.\n";
            }
            else
            {
                int loadedChannels = 0;
                unsigned char* data = stbi_load(
                    inputPath.c_str(),
                    &width,
                    &height,
                    &loadedChannels,
                    channels);

                if (data == nullptr)
                {
                    std::cerr << "Could not load image: "
                              << inputPath << "\n";
                    ok = 0;
                }
                else
                {
                    long long pixelCount =
                        static_cast<long long>(width) * height;
                    long long valueCount = pixelCount * channels;

                    if (width <= 0 || height <= 0 ||
                        pixelCount > INT_MAX || valueCount > INT_MAX ||
                        (!autoK && k > INT_MAX / channels))
                    {
                        std::cerr << "The image or K is too large.\n";
                        ok = 0;
                    }
                    else
                    {
                        image.assign(data, data + valueCount);
                    }

                    stbi_image_free(data);
                }
            }
        }
    }

    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!ok)
    {
        MPI_Finalize();
        return 1;
    }

    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&channels, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&autoK, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&k, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int totalPixels = width * height;
    std::vector<int> pixelCounts(processCount);
    std::vector<int> pixelDisplacements(processCount);
    std::vector<int> valueCounts(processCount);
    std::vector<int> valueDisplacements(processCount);

    int pixelsPerProcess = totalPixels / processCount;
    int remainingPixels = totalPixels % processCount;
    int pixelOffset = 0;

    for (int process = 0; process < processCount; ++process)
    {
        // Give any leftover pixels to the first few ranks.
        pixelCounts[process] =
            pixelsPerProcess + (process < remainingPixels ? 1 : 0);
        pixelDisplacements[process] = pixelOffset;
        valueCounts[process] = pixelCounts[process] * channels;
        valueDisplacements[process] = pixelOffset * channels;
        pixelOffset += pixelCounts[process];
    }

    int localPixelsCount = pixelCounts[rank];
    int localValuesCount = valueCounts[rank];
    std::vector<unsigned char> localPixels(localValuesCount);

    MPI_Barrier(MPI_COMM_WORLD);
    double startTime = MPI_Wtime();

    // Split the image into chunks; each rank gets just its own chunk.
    MPI_Scatterv(
        rank == 0 ? image.data() : nullptr,
        valueCounts.data(),
        valueDisplacements.data(),
        MPI_UNSIGNED_CHAR,
        localPixels.data(),
        localValuesCount,
        MPI_UNSIGNED_CHAR,
        0,
        MPI_COMM_WORLD);

    int maxUsefulK = 0;
    if (rank == 0)
    {
        maxUsefulK = channels == 1
                         ? countDistinctGray(image.data(), totalPixels)
                         : totalPixels;
    }

    MPI_Bcast(&maxUsefulK, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int usedK = k;
    KMeansResult finalRun;
    std::vector<double> centroids;
    SelectionResult selection;
    std::vector<KMeansResult> candidates;

    if (autoK)
    {
        KSelector selector(KSelectionConfig{});
        selection = selector.select(
            [&](int candidateK)
            {
                KMeansResult result = runMpiKMeans(
                    image,
                    localPixels,
                    totalPixels,
                    localPixelsCount,
                    channels,
                    candidateK,
                    rank);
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
        finalRun = runMpiKMeans(
            image,
            localPixels,
            totalPixels,
            localPixelsCount,
            channels,
            k,
            rank);
        centroids = finalRun.centers;
    }

    // Recolor the local pixels using the final cluster centers.
    std::vector<unsigned char> localOutput;
    createSegmentedPixels(
        localPixels,
        localPixelsCount,
        channels,
        centroids,
        usedK,
        localOutput);

    std::vector<unsigned char> output;
    if (rank == 0)
    {
        output.resize(totalPixels * channels);
    }

    // Put all the chunks back together in their original order.
    MPI_Gatherv(
        localOutput.data(),
        localValuesCount,
        MPI_UNSIGNED_CHAR,
        rank == 0 ? output.data() : nullptr,
        valueCounts.data(),
        valueDisplacements.data(),
        MPI_UNSIGNED_CHAR,
        0,
        MPI_COMM_WORLD);

    // The slowest rank determines how long the parallel run took.
    double localTime = MPI_Wtime() - startTime;
    double totalTime = 0.0;
    MPI_Reduce(
        &localTime,
        &totalTime,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD);

    int outputOk = 1;
    if (rank == 0)
    {
        if (!stbi_write_png(
                outputPath.c_str(),
                width,
                height,
                channels,
                output.data(),
                width * channels))
        {
            std::cerr << "Could not save output image: "
                      << outputPath << "\n";
            outputOk = 0;
        }

        std::cout << "Image dimensions: "
                  << width << " x " << height << "\n";
        std::cout << "Channels: " << channels << "\n";
        std::cout << "K mode: " << (autoK ? "auto" : "fixed") << "\n";
        std::cout << "K used: " << usedK << "\n";
        if (autoK)
        {
            std::cout << "K-selection reason: "
                      << toString(selection.reason) << "\n";
        }
        std::cout << "MPI processes: " << processCount << "\n";
        std::cout << "Completed iterations: "
                  << finalRun.iterations << "\n";
        std::cout << "Converged: "
                  << (finalRun.converged ? "yes" : "no") << "\n";
        std::cout << "Final centroids:\n";

        for (int cluster = 0; cluster < usedK; ++cluster)
        {
            std::cout << "  " << cluster << ":";

            for (int channel = 0; channel < channels; ++channel)
            {
                std::cout << " "
                          << centroids[cluster * channels + channel];
            }

            std::cout << "\n";
        }

        std::cout << "Execution time: "
                  << totalTime << " seconds\n";
        std::cout << "Output image path: "
                  << outputPath << "\n";
    }

    MPI_Bcast(&outputOk, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Finalize();
    return outputOk ? 0 : 1;
}
