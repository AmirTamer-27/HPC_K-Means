#include "k_selection.h"

#include <chrono>
#include <stdexcept>

const double EPS = 1e-12;

static double nowMs()
{
    auto t = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double, std::milli>(t).count();
}

const char *toString(ElbowReason reason)
{
    switch (reason)
    {
    case ElbowReason::ConstantData:
        return "constant_data";
    case ElbowReason::ExactFit:
        return "exact_fit";
    case ElbowReason::TooFewCandidates:
        return "too_few_candidates";
    case ElbowReason::FlatCurve:
        return "flat_curve";
    case ElbowReason::Elbow:
        return "elbow";
    case ElbowReason::NoElbow:
        return "no_elbow";
    }
    return "unknown";
}

KSelector::KSelector(KSelectionConfig config)
{
    config_ = config;
}

SelectionResult KSelector::select(const KMeansFn &runKMeans, int maxUsefulK) const
{
    int kMax = config_.kMax;
    if (kMax > maxUsefulK)
        kMax = maxUsefulK;
    if (kMax < 1)
        kMax = 1;

    SelectionResult out;
    std::vector<std::vector<double>> allCenters;
    for (int k = 1; k <= kMax; k++)
    {
        double start = nowMs();
        KMeansResult result = runKMeans(k);
        double elapsed = nowMs() - start;

        if (result.wcss < 0.0)
            throw std::runtime_error("K-Means wrapper did not fill in wcss");

        out.ks.push_back(k);
        out.wcss.push_back(result.wcss);
        out.candidateMs.push_back(elapsed);
        allCenters.push_back(result.centers);
    }

    ElbowDecision decision = findElbow(out.ks, out.wcss, config_.fallbackK);
    out.selectedK = decision.k;
    out.centers = allCenters[decision.k - 1];
    out.reason = decision.reason;
    out.gaps = decision.gaps;
    return out;
}

ElbowDecision KSelector::findElbow(const std::vector<int> &ks,
                                   const std::vector<double> &wcss,
                                   int fallbackK)
{
    int n = ks.size();
    ElbowDecision d;
    d.gaps.assign(n, 0.0);

    int fallback = fallbackK;
    if (fallback > ks[n - 1])
        fallback = ks[n - 1];
    if (fallback < ks[0])
        fallback = ks[0];

    if (wcss[0] <= EPS)
    {
        d.k = ks[0];
        d.reason = ElbowReason::ConstantData;
        return d;
    }

    for (int i = 1; i < n; i++)
    {
        if (wcss[i] <= EPS * wcss[0])
        {
            d.k = ks[i];
            d.reason = ElbowReason::ExactFit;
            return d;
        }
    }

    if (n < 3)
    {
        d.k = fallback;
        d.reason = ElbowReason::TooFewCandidates;
        return d;
    }

    double lo = wcss[0];
    double hi = wcss[0];
    for (int i = 1; i < n; i++)
    {
        if (wcss[i] < lo)
            lo = wcss[i];
        if (wcss[i] > hi)
            hi = wcss[i];
    }
    if (hi - lo <= EPS * hi)
    {
        d.k = ks[0];
        d.reason = ElbowReason::FlatCurve;
        return d;
    }

    std::vector<double> x(n);
    std::vector<double> y(n);
    for (int i = 0; i < n; i++)
    {
        x[i] = (double)(ks[i] - ks[0]) / (ks[n - 1] - ks[0]);
        y[i] = (wcss[i] - lo) / (hi - lo);
    }

    double slope = y[n - 1] - y[0];

    int best = 0;
    double bestGap = 0.0;
    for (int i = 1; i < n - 1; i++)
    {
        double chordY = y[0] + slope * x[i];
        double gap = chordY - y[i];
        d.gaps[i] = gap;
        if (gap > bestGap)
        {
            bestGap = gap;
            best = i;
        }
    }

    if (best == 0)
    {
        d.k = fallback;
        d.reason = ElbowReason::NoElbow;
        return d;
    }

    d.k = ks[best];
    d.reason = ElbowReason::Elbow;
    return d;
}
