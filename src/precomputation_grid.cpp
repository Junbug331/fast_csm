#include "fast_csm/precomputation_grid.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <deque>

#include "fast_csm/occupancy_grid.h"

namespace fast_csm {
namespace {

// Amortized O(1) sliding-window maximum (monotonic deque).
class SlidingWindowMaximum {
 public:
  void AddValue(float v) {
    while (!q_.empty() && v > q_.back()) q_.pop_back();
    q_.push_back(v);
  }
  void RemoveValue(float v) {
    assert(!q_.empty());
    if (v == q_.front()) q_.pop_front();
  }
  float GetMaximum() const {
    assert(!q_.empty());
    return q_.front();
  }
  bool empty() const { return q_.empty(); }
 private:
  std::deque<float> q_;
};

uint8_t ComputeCellValue(float probability) {
  const float clamped =
      std::max(0.f, std::min(1.f, probability));
  return static_cast<uint8_t>(std::lround(clamped * 255.f));
}

}  // namespace

PrecomputationGrid2D::PrecomputationGrid2D(
    const OccupancyGrid& grid, const CellLimits& limits, int width,
    std::vector<float>* reusable_intermediate_grid)
    : offset_(-width + 1, -width + 1),
      wide_limits_(limits.num_x_cells + width - 1,
                   limits.num_y_cells + width - 1),
      cells_(static_cast<size_t>(limits.num_x_cells + width - 1) *
                 static_cast<size_t>(limits.num_y_cells + width - 1),
             0) {
  assert(width >= 1);
  assert(limits.num_x_cells >= 1);
  assert(limits.num_y_cells >= 1);

  const int stride = wide_limits_.num_x_cells;

  std::vector<float>& intermediate = *reusable_intermediate_grid;
  intermediate.assign(static_cast<size_t>(wide_limits_.num_x_cells) *
                          static_cast<size_t>(limits.num_y_cells),
                      0.f);

  // Pass 1: sliding-window max along the first axis (x_index).
  for (int y = 0; y < limits.num_y_cells; ++y) {
    SlidingWindowMaximum cur;
    cur.AddValue(grid.GetProbabilityUnchecked(0, y));
    for (int x = -width + 1; x < 0; ++x) {
      intermediate[x + width - 1 + y * stride] = cur.GetMaximum();
      if (x + width < limits.num_x_cells) {
        cur.AddValue(grid.GetProbabilityUnchecked(x + width, y));
      }
    }
    for (int x = 0; x < limits.num_x_cells - width; ++x) {
      intermediate[x + width - 1 + y * stride] = cur.GetMaximum();
      cur.RemoveValue(grid.GetProbabilityUnchecked(x, y));
      cur.AddValue(grid.GetProbabilityUnchecked(x + width, y));
    }
    for (int x = std::max(limits.num_x_cells - width, 0);
         x < limits.num_x_cells; ++x) {
      intermediate[x + width - 1 + y * stride] = cur.GetMaximum();
      cur.RemoveValue(grid.GetProbabilityUnchecked(x, y));
    }
    assert(cur.empty());
  }

  // Pass 2: sliding-window max along the second axis (y_index).
  for (int x = 0; x < wide_limits_.num_x_cells; ++x) {
    SlidingWindowMaximum cur;
    cur.AddValue(intermediate[x]);
    for (int y = -width + 1; y < 0; ++y) {
      cells_[x + (y + width - 1) * stride] =
          ComputeCellValue(cur.GetMaximum());
      if (y + width < limits.num_y_cells) {
        cur.AddValue(intermediate[x + (y + width) * stride]);
      }
    }
    for (int y = 0; y < limits.num_y_cells - width; ++y) {
      cells_[x + (y + width - 1) * stride] =
          ComputeCellValue(cur.GetMaximum());
      cur.RemoveValue(intermediate[x + y * stride]);
      cur.AddValue(intermediate[x + (y + width) * stride]);
    }
    for (int y = std::max(limits.num_y_cells - width, 0);
         y < limits.num_y_cells; ++y) {
      cells_[x + (y + width - 1) * stride] =
          ComputeCellValue(cur.GetMaximum());
      cur.RemoveValue(intermediate[x + y * stride]);
    }
    assert(cur.empty());
  }
}

PrecomputationGridStack2D::PrecomputationGridStack2D(
    const OccupancyGrid& grid, int branch_and_bound_depth) {
  assert(branch_and_bound_depth >= 1);
  const int max_width = 1 << (branch_and_bound_depth - 1);
  precomputation_grids_.reserve(branch_and_bound_depth);

  std::vector<float> reusable;
  const CellLimits limits = grid.cell_limits();
  reusable.reserve(static_cast<size_t>(limits.num_x_cells + max_width - 1) *
                   static_cast<size_t>(limits.num_y_cells));

  for (int i = 0; i < branch_and_bound_depth; ++i) {
    const int width = 1 << i;
    precomputation_grids_.emplace_back(grid, limits, width, &reusable);
  }
}

}  // namespace fast_csm
