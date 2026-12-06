// Tests for automatic K selection. No framework needed:
//   clang++ -std=c++17 -I common tests/test_k_selection.cpp common/k_selection.cpp common/kmeans_utils.cpp -o test_k_selection
#include <cmath>
#include <cstdio>
#include <vector>

#include "k_selection.h"
#include "kmeans_utils.h"

static int failures = 0;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL line %d: %s\n", __LINE__, #cond);        \
            ++failures;                                                \
        }                                                              \
    } while (0)

static std::vector<int> range1(int n) {
    std::vector<int> ks;
    for (int k = 1; k <= n; ++k) ks.push_back(k);
    return ks;
}

static void expectElbow(const std::vector<double>& wcss, int expectedK, ElbowReason expectedReason) {
    const ElbowDecision d = KSelector::findElbow(range1(static_cast<int>(wcss.size())), wcss, 3);
    if (d.k != expectedK || d.reason != expectedReason) {
        std::printf("FAIL: expected K=%d (%s), got K=%d (%s)\n", expectedK, toString(expectedReason), d.k,
                    toString(d.reason));
        ++failures;
    }
}

// Stand-in for a real K-Means wrapper: puts each pixel into one of K equal-width
// intensity bins, then fills centers and WCSS exactly as a real wrapper must.
static KMeansResult binningStub(const std::vector<unsigned char>& pixels, int k) {
    KMeansResult r;
    r.k = k;
    r.dims = 1;
    r.labels.resize(pixels.size());
    std::vector<double> sums(k, 0.0);
    std::vector<long long> counts(k, 0);
    for (int i = 0; i < (int)pixels.size(); ++i) {
        int label = pixels[i] * k / 256;
        if (label > k - 1) label = k - 1;
        r.labels[i] = label;
        sums[label] += pixels[i];
        ++counts[label];
    }
    r.centers.assign(k, 0.0);
    for (int j = 0; j < k; ++j) r.centers[j] = counts[j] ? sums[j] / counts[j] : 0.0;
    r.wcss = wcssRange(pixels.data(), r.labels.data(), r.centers.data(), 1, 0, (int)pixels.size());
    r.converged = true;
    return r;
}

int main() {
    // --- findElbow on hand-made curves ---
    expectElbow({1600, 950, 550, 230, 195, 175, 160}, 4, ElbowReason::Elbow);   // roadmap example
    expectElbow({1600, 950, 550, 230, 195, 175, 180}, 4, ElbowReason::Elbow);   // bump at the end
    expectElbow({0, 0, 0}, 1, ElbowReason::ConstantData);
    expectElbow({100, 0, 0}, 2, ElbowReason::ExactFit);
    expectElbow({100, 100, 100}, 1, ElbowReason::FlatCurve);
    expectElbow({100, 80, 60, 40, 20}, 3, ElbowReason::NoElbow);              // straight line
    expectElbow({100, 50}, 2, ElbowReason::TooFewCandidates);                 // fallback 3 clamped to 2
    expectElbow({110, 35, 10, 10, 10}, 2, ElbowReason::Elbow);                // tie K=2/K=3 -> smaller

    // --- wcssRange on the roadmap's 15-pixel example ---
    const std::vector<unsigned char> px = {10, 20, 100, 110, 220, 15, 25, 105, 115, 230, 30, 40, 120, 130, 240};
    const std::vector<int> lab = {0, 0, 1, 1, 2, 0, 0, 1, 1, 2, 0, 0, 1, 1, 2};
    const std::vector<double> cen = {140.0 / 6, 680.0 / 6, 230.0};
    const double full = wcssRange(px.data(), lab.data(), cen.data(), 1, 0, 15);
    CHECK(std::fabs(full - 4100.0 / 3) < 1e-9);  // 1366.67
    // Split into two ranges, as two threads / ranks would, then add: same total.
    const double split = wcssRange(px.data(), lab.data(), cen.data(), 1, 0, 7) +
                         wcssRange(px.data(), lab.data(), cen.data(), 1, 7, 15);
    CHECK(std::fabs(split - full) < 1e-9);

    // --- wcssRange with RGB (dims = 3): (100,50,10) and (120,70,30) around (110,60,20) ---
    const std::vector<unsigned char> rgb = {100, 50, 10, 120, 70, 30};
    const std::vector<int> rgbLab = {0, 0};
    const std::vector<double> rgbCen = {110, 60, 20};
    CHECK(std::fabs(wcssRange(rgb.data(), rgbLab.data(), rgbCen.data(), 3, 0, 2) - 600.0) < 1e-9);

    CHECK(countDistinctGray(px.data(), 15) == 15);

    // --- Full select() with a fake wrapper returning the roadmap curve ---
    {
        const std::vector<double> curve = {1600, 950, 550, 230, 195, 175, 160};
        KSelector selector(KSelectionConfig{10, 3});
        const SelectionResult s = selector.select(
            [&](int k) {
                KMeansResult r;
                r.k = k;
                r.wcss = curve[k - 1];
                return r;
            },
            (int)curve.size());  // data allows only 7 candidates, so kMax 10 is clamped to 7
        CHECK(s.ks.size() == 7);
        CHECK(s.selectedK == 4);
        CHECK(s.reason == ElbowReason::Elbow);
    }

    // --- select() rejects a wrapper that forgot to fill wcss ---
    {
        KSelector selector(KSelectionConfig{5, 3});
        bool threw = false;
        try {
            selector.select([](int k) { KMeansResult r; r.k = k; return r; }, 5);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }

    // --- End to end with the binning stub: two-tone image -> exact fit at K=2 ---
    {
        std::vector<unsigned char> img(100);
        for (int i = 0; i < (int)img.size(); ++i) img[i] = (i % 2) ? 220 : 30;
        const int maxK = countDistinctGray(img.data(), (int)img.size());
        KSelector selector(KSelectionConfig{10, 3});
        const SelectionResult s = selector.select([&](int k) { return binningStub(img, k); }, maxK);
        CHECK(s.ks.size() == 2);  // clamped to 2 distinct values
        CHECK(s.selectedK == 2);
        CHECK(s.reason == ElbowReason::ExactFit);
    }

    // --- End to end: 4 equally spaced noisy gray bands, Kmax 10 (printed, see notes) ---
    {
        std::vector<unsigned char> img;
        const int bands[4] = {30, 100, 170, 240};
        for (int b = 0; b < 4; ++b)
            for (int i = 0; i < 25; ++i) img.push_back((unsigned char)(bands[b] + (i % 5) - 2));
        for (int kMax : {6, 10, 15}) {
            KSelector selector(KSelectionConfig{kMax, 3});
            const SelectionResult s = selector.select([&](int k) { return binningStub(img, k); }, 256);
            std::printf("4 bands, kMax=%2d -> K=%d (%s)  WCSS:", kMax, s.selectedK, toString(s.reason));
            for (double w : s.wcss) std::printf(" %.0f", w);
            std::printf("\n");
        }
    }

    std::printf(failures ? "%d FAILURE(S)\n" : "All tests passed\n", failures);
    return failures ? 1 : 0;
}
