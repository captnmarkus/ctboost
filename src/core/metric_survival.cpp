#include "metric_internal.hpp"
#include "objective_internal.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace {

class CoxMetric final : public ctboost::MetricFunction {
 public:
  double Evaluate(const std::vector<float>& preds,
                  const std::vector<float>& labels,
                  const std::vector<float>& weights,
                  int,
                  const ctboost::RankingMetadataView*) const override {
    return ctboost::detail::CoxLossAndDerivatives(preds, labels, &weights, nullptr, nullptr);
  }

  bool HigherIsBetter() const noexcept override { return false; }
};

class SurvivalExponentialMetric final : public ctboost::MetricFunction {
 public:
  double Evaluate(const std::vector<float>& preds,
                  const std::vector<float>& labels,
                  const std::vector<float>& weights,
                  int,
                  const ctboost::RankingMetadataView*) const override {
    ctboost::detail::ValidatePredictionLabelWeightSizes(preds, labels, weights);
    const std::vector<ctboost::detail::MetricSurvivalLabel> survival =
        ctboost::detail::ParseSignedMetricSurvivalLabels(labels, "survival exponential metric");

    double loss_sum = 0.0;
    double weight_sum = 0.0;
    for (std::size_t index = 0; index < preds.size(); ++index) {
      const double hazard = std::exp(static_cast<double>(preds[index]));
      const double event = survival[index].event ? 1.0 : 0.0;
      const double sample_weight = static_cast<double>(weights[index]);
      loss_sum +=
          sample_weight * (hazard * survival[index].time - event * static_cast<double>(preds[index]));
      weight_sum += sample_weight;
    }
    return weight_sum <= 0.0 ? 0.0 : loss_sum / weight_sum;
  }

  bool HigherIsBetter() const noexcept override { return false; }
};

class ConcordanceIndexMetric final : public ctboost::MetricFunction {
 public:
  double Evaluate(const std::vector<float>& preds,
                  const std::vector<float>& labels,
                  const std::vector<float>& weights,
                  int,
                  const ctboost::RankingMetadataView*) const override {
    ctboost::detail::ValidatePredictionLabelWeightSizes(preds, labels, weights);
    const std::vector<ctboost::detail::MetricSurvivalLabel> survival =
        ctboost::detail::ParseSignedMetricSurvivalLabels(labels, "cindex");

    double concordant = 0.0;
    double comparable = 0.0;
    for (std::size_t i = 0; i < preds.size(); ++i) {
      if (!survival[i].event) {
        continue;
      }
      for (std::size_t j = 0; j < preds.size(); ++j) {
        if (i == j) {
          continue;
        }
        if (survival[j].time <= survival[i].time) {
          continue;
        }
        const double pair_weight =
            static_cast<double>(weights[i]) * static_cast<double>(weights[j]);
        if (pair_weight <= 0.0) {
          continue;
        }
        comparable += pair_weight;
        if (preds[i] > preds[j]) {
          concordant += pair_weight;
        } else if (preds[i] == preds[j]) {
          concordant += 0.5 * pair_weight;
        }
      }
    }
    return comparable <= 0.0 ? 0.0 : concordant / comparable;
  }

  bool HigherIsBetter() const noexcept override { return true; }
};

}  // namespace

namespace ctboost::detail {

std::unique_ptr<MetricFunction> CreateSurvivalMetric(std::string_view normalized,
                                                     const ObjectiveConfig&) {
  if (normalized == "cox" || normalized == "coxph" || normalized == "survival:cox") {
    return std::make_unique<CoxMetric>();
  }
  if (normalized == "survivalexponential" || normalized == "survival_exp" ||
      normalized == "survival:exponential") {
    return std::make_unique<SurvivalExponentialMetric>();
  }
  if (normalized == "cindex" || normalized == "concordance_index") {
    return std::make_unique<ConcordanceIndexMetric>();
  }
  return nullptr;
}

}  // namespace ctboost::detail
