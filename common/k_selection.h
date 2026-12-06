#pragma once

#include <functional>
#include <vector>

#include "config.h"
#include "kmeans_utils.h"

using KMeansFn = std::function<KMeansResult(int k)>;

enum class ElbowReason
{
    ConstantData,
    ExactFit,
    TooFewCandidates,
    FlatCurve,
    Elbow,
    NoElbow
};

const char *toString(ElbowReason reason);

struct ElbowDecision
{
    int k = 1;
    ElbowReason reason = ElbowReason::NoElbow;
    std::vector<double> gaps;
};

struct SelectionResult
{
    int selectedK = 1;
    ElbowReason reason = ElbowReason::NoElbow;
    std::vector<double> centers;
    std::vector<int> ks;
    std::vector<double> wcss;
    std::vector<double> gaps;
    std::vector<double> candidateMs;
};

class KSelector
{
public:
    KSelector(KSelectionConfig config);

    SelectionResult select(const KMeansFn &runKMeans, int maxUsefulK) const;

    static ElbowDecision findElbow(const std::vector<int> &ks,
                                   const std::vector<double> &wcss,
                                   int fallbackK);

private:
    KSelectionConfig config_;
};
