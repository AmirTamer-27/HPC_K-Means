// Checks that the OpenMP backend gives the same results as the sequential one.
//   g++ -O2 -fopenmp -std=c++17 -I common -I openmp tests/test_openmp_equivalence.cpp sequential/wrapper.cpp openmp/wrapper.cpp common/kmeans_utils.cpp common/k_selection.cpp -o test_openmp_equivalence
//
// For each synthetic image, fixed K and thread count 1, 2, 3, 4, 8:
//   centers bit-identical, iterations and converged equal, WCSS within 1e-9
//   relative, segmented pixels byte-identical.
// Then K selection with both wrappers: same selected K, reason and centers.
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "config.h"
#include "k_selection.h"
#include "kmeans_openmp.h"
#include "kmeans_utils.h"

KMeansResult runKMeans(const std::vector<unsigned char> &pixels,
                       int pixelCount,
                       int channels,
                       int k);

namespace
{
int failures = 0;
int checks = 0;

void check(bool ok, const std::string &what)
{
    ++checks;
    if (!ok)
    {
        ++failures;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

bool closeRelative(double a, double b)
{
    double scale = std::max(std::fabs(a), std::fabs(b));
    return std::fabs(a - b) <= 1e-9 * scale;
}

struct Image
{
    std::string name;
    int channels;
    std::vector<unsigned char> pixels;
    int count() const { return static_cast<int>(pixels.size()) / channels; }
};

unsigned int lcgState = 12345u;
unsigned char nextRandom()
{
    lcgState = lcgState * 1664525u + 1013904223u;
    return static_cast<unsigned char>(lcgState >> 24);
}

std::vector<Image> makeImages()
{
    std::vector<Image> images;

    Image twoTone{"two-tone gray (N=100)", 1, {}};
    for (int i = 0; i < 100; ++i)
        twoTone.pixels.push_back((i % 2) ? 220 : 30);
    images.push_back(twoTone);

    Image constant{"constant gray (N=50)", 1, std::vector<unsigned char>(50, 77)};
    images.push_back(constant);

    Image bands{"4 gray bands with noise (N=1000)", 1, {}};
    const int levels[4] = {30, 100, 170, 240};
    for (int b = 0; b < 4; ++b)
        for (int i = 0; i < 250; ++i)
            bands.pixels.push_back(static_cast<unsigned char>(levels[b] + (i % 7) - 3));
    images.push_back(bands);

    Image patches{"RGB patches with noise (N=37*29)", 3, {}};
    const int colors[4][3] = {{200, 30, 30}, {30, 200, 30}, {30, 30, 200}, {220, 220, 40}};
    for (int y = 0; y < 29; ++y)
        for (int x = 0; x < 37; ++x)
        {
            int patch = (y < 15 ? 0 : 2) + (x < 18 ? 0 : 1);
            for (int c = 0; c < 3; ++c)
                patches.pixels.push_back(
                    static_cast<unsigned char>(colors[patch][c] + (nextRandom() % 9) - 4));
        }
    images.push_back(patches);

    Image randomGray{"random gray (N=1009, prime)", 1, {}};
    for (int i = 0; i < 1009; ++i)
        randomGray.pixels.push_back(nextRandom());
    images.push_back(randomGray);

    Image randomRgb{"random RGB (N=997, prime)", 3, {}};
    for (int i = 0; i < 997 * 3; ++i)
        randomRgb.pixels.push_back(nextRandom());
    images.push_back(randomRgb);

    Image tiny{"tiny gray (N=3 < threads)", 1, {10, 200, 90}};
    images.push_back(tiny);

    Image tinyRgb{"tiny RGB (N=5 < threads)", 3, {255, 0, 0, 0, 255, 0, 250, 5, 0, 0, 0, 255, 1, 2, 250}};
    images.push_back(tinyRgb);

    return images;
}

int teamSize()
{
    int size = 0;
#pragma omp parallel
    {
        if (omp_get_thread_num() == 0)
            size = omp_get_num_threads();
    }
    return size;
}

void compareFixedK(const Image &img, int k, int threads)
{
    const int n = img.count();
    const int ch = img.channels;
    char tag[160];
    std::snprintf(tag, sizeof(tag), "%s, K=%d, threads=%d", img.name.c_str(), k, threads);

    KMeansResult seq = runKMeans(img.pixels, n, ch, k);
    KMeansResult omp = runKMeansOpenMP(img.pixels, n, ch, k);

    check(omp.k == k && omp.dims == ch, std::string(tag) + ": k/dims");
    check(seq.centers == omp.centers, std::string(tag) + ": centers bit-identical");
    check(seq.iterations == omp.iterations, std::string(tag) + ": iterations");
    check(seq.converged == omp.converged, std::string(tag) + ": converged");
    check(omp.wcss >= 0.0, std::string(tag) + ": WCSS non-negative");
    check(closeRelative(seq.wcss, omp.wcss), std::string(tag) + ": WCSS within 1e-9 relative");

    std::vector<unsigned char> seqOut;
    std::vector<unsigned char> ompOut;
    createSegmentedPixels(img.pixels, n, ch, seq.centers, k, seqOut);
    createSegmentedPixelsOpenMP(img.pixels, n, ch, omp.centers, k, ompOut);
    check(seqOut == ompOut, std::string(tag) + ": segmented pixels byte-identical");
}

void compareSelection(const Image &img, int threads, int expectedK, const char *expectedReason)
{
    const int n = img.count();
    const int ch = img.channels;
    const int maxUsefulK = (ch == 1) ? countDistinctGray(img.pixels.data(), n) : n;
    KSelector selector{KSelectionConfig{}};

    SelectionResult seq = selector.select(
        [&](int k) { return runKMeans(img.pixels, n, ch, k); }, maxUsefulK);
    SelectionResult omp = selector.select(
        [&](int k) { return runKMeansOpenMP(img.pixels, n, ch, k); }, maxUsefulK);

    char tag[160];
    std::snprintf(tag, sizeof(tag), "%s, auto K, threads=%d", img.name.c_str(), threads);

    check(seq.selectedK == omp.selectedK, std::string(tag) + ": selected K");
    check(seq.reason == omp.reason, std::string(tag) + ": reason");
    check(seq.ks == omp.ks, std::string(tag) + ": candidate list");
    check(seq.centers == omp.centers, std::string(tag) + ": selected centers bit-identical");
    for (std::size_t i = 0; i < seq.wcss.size() && i < omp.wcss.size(); ++i)
        check(closeRelative(seq.wcss[i], omp.wcss[i]), std::string(tag) + ": candidate WCSS");

    if (expectedK > 0)
    {
        check(omp.selectedK == expectedK, std::string(tag) + ": expected K");
        check(std::string(toString(omp.reason)) == expectedReason,
              std::string(tag) + ": expected reason " + expectedReason);
    }

    if (threads == 1)
        std::printf("  %-34s auto -> K=%d (%s)\n", img.name.c_str(), omp.selectedK,
                    toString(omp.reason));
}
} // namespace

int main()
{
    omp_set_dynamic(0);
    const std::vector<Image> images = makeImages();
    const int threadCounts[] = {1, 2, 3, 4, 8};
    const int fixedKs[] = {1, 2, 3, 4, 5, 8};

    std::printf("Selections:\n");
    for (int threads : threadCounts)
    {
        omp_set_num_threads(threads);
        check(teamSize() == threads, "team size equals requested threads");

        for (const Image &img : images)
        {
            for (int k : fixedKs)
                compareFixedK(img, k, threads);

            if (img.name.rfind("two-tone", 0) == 0)
                compareSelection(img, threads, 2, "exact_fit");
            else if (img.name.rfind("constant", 0) == 0)
                compareSelection(img, threads, 1, "constant_data");
            else
                compareSelection(img, threads, 0, nullptr);
        }
    }

    std::printf("%d checks, %d failure(s)\n", checks, failures);
    std::printf(failures ? "FAIL\n" : "PASS\n");
    return failures ? 1 : 0;
}
