"""Instrument scratch trees only. Never time the probe builds."""
import argparse
from pathlib import Path

PROBE = r"""
#include <cstdio>
namespace {
struct HistogramStorage {
  const void* original;
  explicit HistogramStorage(const ctboost::NodeHistogramSet& h) : original(h.by_feature.data()) {}
  void report(const char* site, const ctboost::NodeHistogramSet& h) const {
    const bool copied = h.by_feature.data() != original;
    std::size_t count = 0, bytes = 0;
    for (const auto& bin : h.by_feature) {
      for (const auto* v : {&bin.gradient_sums, &bin.hessian_sums, &bin.weight_sums}) {
        if (!v->empty()) {
          ++count;
          bytes += v->size() * sizeof(double);
        }
      }
    }
    std::fprintf(stderr, "HIST %s %d %zu %zu\n", site, int(copied), count, bytes);
  }
};
}
"""


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def instrument(directory):
    if (directory / ".git").exists():
        raise ValueError("Use a disposable source archive, not a checkout")
    for name in ("tree_build_cpu.cpp", "tree_build_children.cpp"):
        path = directory / "src" / "core" / name
        text = path.read_text(encoding="utf-8")
        include = '#include "tree_internal.hpp"'
        text = replace(text, include, include + "\n" + PROBE)
        if name == "tree_build_cpu.cpp":
            dest = "owned_node_stats" if "owned_node_stats" in text else "node_stats"
            anchor = f"    {dest} = detail::AllReduceNodeHistogramSet("
            text = replace(text, anchor, "    HistogramStorage before(local_node_stats);\n" + anchor)
            anchor = "    histogram_ms =\n"
            text = replace(text, anchor, f'    before.report("root", {dest});\n' + anchor)
            anchor = "  const std::size_t effective_row_count ="
            text = replace(text, anchor, '  if (precomputed_node_stats) HistogramStorage(*precomputed_node_stats).report("child", node_stats);\n' + anchor)
        else:
            anchor = "  NodeHistogramSet direct_child_stats ="
            text = replace(text, anchor, "  HistogramStorage before(local_direct_child_stats);\n" + anchor)
            anchor = "  const double direct_child_histogram_ms ="
            text = replace(text, anchor, '  before.report("direct", direct_child_stats);\n' + anchor)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    instrument(parser.parse_args().archive)
