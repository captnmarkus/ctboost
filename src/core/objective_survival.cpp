#include "objective_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ctboost::detail {

// Weighted Breslow partial likelihood. Each successive risk set includes
// all earlier rows in descending time order, including ties at its event time.
double CoxLossAndDerivatives(const std::vector<float>& preds,
                             const std::vector<float>& labels,
                             const std::vector<float>* weights,
                             std::vector<float>* gradients,
                             std::vector<float>* hessians) {
  ValidatePredictionLabelSizes(preds, labels);
  if (weights != nullptr && weights->size() != labels.size()) {
    throw std::invalid_argument("Cox row weights must match the number of labels");
  }
  const auto survival = ParseSignedSurvivalLabels(labels, "cox");
  const auto weight = [weights](std::size_t row) -> double {
    return weights == nullptr ? 1.0 : (*weights)[row];
  };
  std::vector<std::size_t> order;
  order.reserve(labels.size());
  for (std::size_t row = 0; row < labels.size(); ++row) {
    if (!std::isfinite(weight(row)) || weight(row) < 0.0) {
      throw std::invalid_argument("Cox weights must be finite and non-negative");
    }
    if (weight(row) > 0.0) {
      order.push_back(row);
    }
  }
  std::sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
    return survival[lhs].time > survival[rhs].time;
  });

  struct RiskSet {
    std::size_t begin;
    std::size_t end;
    double offset;
    double risk;
    double events;
  };
  std::vector<RiskSet> sets;
  double offset = -std::numeric_limits<double>::infinity();
  double risk = 0.0;
  double total_events = 0.0;
  double loss = 0.0;
  for (std::size_t begin = 0; begin < order.size();) {
    const double time = survival[order[begin]].time;
    std::size_t end = begin;
    double events = 0.0;
    while (end < order.size() && survival[order[end]].time == time) {
      const auto row = order[end++];
      const double margin = preds[row];
      // A single global shift can underflow the entire first risk set.
      if (margin > offset) {
        risk *= std::exp(offset - margin);
        offset = margin;
      }
      risk += weight(row) * std::exp(margin - offset);
      if (survival[row].event) {
        events += weight(row);
      }
    }
    total_events += events;
    if (gradients != nullptr) {
      sets.push_back({begin, end, offset, risk, events});
    } else if (events > 0.0) {
      loss += events * std::log(risk);
      for (std::size_t i = begin; i < end; ++i) {
        const auto row = order[i];
        if (survival[row].event) {
          loss += weight(row) * (offset - preds[row]);
        }
      }
    }
    begin = end;
  }
  if (!(total_events > 0.0)) {
    throw std::invalid_argument("Cox requires at least one observed event with positive weight");
  }
  if (gradients == nullptr) {
    return loss / total_events;
  }

  gradients->assign(labels.size(), 0.0F);
  hessians->assign(labels.size(), 0.0F);
  double first = 0.0;
  double second = 0.0;
  // Reverse cumulative sums of event mass divided by risk and risk squared,
  // expressed in each set's local scale. The rescaling factor is at most 1.
  for (auto it = sets.rbegin(); it != sets.rend(); ++it) {
    const double rescale = std::exp(it->offset - offset);
    offset = it->offset;
    first = first * rescale + it->events / it->risk;
    second = second * rescale * rescale + it->events / (it->risk * it->risk);
    for (std::size_t i = it->begin; i < it->end; ++i) {
      const auto row = order[i];
      const double relative = std::exp(static_cast<double>(preds[row]) - offset);
      // The tree builder supplies the outer factor of weight(row).
      const double expected = relative * first;
      const double curvature = expected - weight(row) * relative * relative * second;
      (*gradients)[row] = static_cast<float>(expected - (survival[row].event ? 1.0 : 0.0));
      (*hessians)[row] = static_cast<float>(std::max(curvature, 1e-12));
    }
  }
  return 0.0;
}

}  // namespace ctboost::detail

namespace ctboost {

void CoxLoss::compute_gradients(const std::vector<float>& preds,
                                const std::vector<float>& labels,
                                std::vector<float>& out_g,
                                std::vector<float>& out_h,
                                int num_classes,
                                const RankingMetadataView* ranking) const {
  if (num_classes != 1) {
    throw std::invalid_argument("cox loss expects num_classes equal to one");
  }
  detail::CoxLossAndDerivatives(
      preds, labels, ranking == nullptr ? nullptr : ranking->row_weights, &out_g, &out_h);
}

void SurvivalExponentialLoss::compute_gradients(const std::vector<float>& preds,
                                                const std::vector<float>& labels,
                                                std::vector<float>& out_g,
                                                std::vector<float>& out_h,
                                                int num_classes,
                                                const RankingMetadataView*) const {
  if (num_classes != 1) {
    throw std::invalid_argument("survival exponential loss expects num_classes equal to one");
  }
  detail::ValidatePredictionLabelSizes(preds, labels);
  const std::vector<detail::SurvivalLabel> survival =
      detail::ParseSignedSurvivalLabels(labels, "survival exponential loss");

  out_g.resize(preds.size());
  out_h.resize(preds.size());
  for (std::size_t index = 0; index < preds.size(); ++index) {
    const double hazard = std::exp(static_cast<double>(preds[index]));
    const double time = survival[index].time;
    const double event = survival[index].event ? 1.0 : 0.0;
    out_g[index] = static_cast<float>(hazard * time - event);
    out_h[index] = static_cast<float>(std::max(hazard * time, 1e-12));
  }
}

}  // namespace ctboost

namespace ctboost::detail {

std::unique_ptr<ObjectiveFunction> CreateSurvivalObjective(std::string_view normalized,
                                                           const ObjectiveConfig&) {
  if (normalized == "cox" || normalized == "coxph" || normalized == "survival:cox") {
    return std::make_unique<CoxLoss>();
  }
  if (normalized == "survivalexponential" || normalized == "survival_exp" ||
      normalized == "survival:exponential") {
    return std::make_unique<SurvivalExponentialLoss>();
  }
  return nullptr;
}

}  // namespace ctboost::detail
