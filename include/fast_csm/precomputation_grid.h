#ifndef FAST_CSM_PRECOMPUTATION_GRID_H_
#define FAST_CSM_PRECOMPUTATION_GRID_H_

#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "fast_csm/types.h"

namespace fast_csm {

class OccupancyGrid;

// A grid whose cell (x0, y0) stores the maximum probability in the
// (width × width) region defined by x0 <= x < x0 + width, y0 <= y < y0 + width.
// Values are quantized to uint8 ∈ [0, 255] mapping linearly to [0, 1].
class PrecomputationGrid2D {
 public:
  PrecomputationGrid2D(const OccupancyGrid& grid, const CellLimits& limits,
                       int width,
                       std::vector<float>* reusable_intermediate_grid);

  int GetValue(const Eigen::Array2i& xy_index) const {
    const Eigen::Array2i local = xy_index - offset_;
    if (static_cast<unsigned>(local.x()) >=
            static_cast<unsigned>(wide_limits_.num_x_cells) ||
        static_cast<unsigned>(local.y()) >=
            static_cast<unsigned>(wide_limits_.num_y_cells)) {
      return 0;
    }
    return cells_[local.x() + local.y() * wide_limits_.num_x_cells];
  }

  float ToScore(float value) const { return value / 255.f; }

 private:
  Eigen::Array2i offset_;
  CellLimits wide_limits_;
  std::vector<uint8_t> cells_;
};

class PrecomputationGridStack2D {
 public:
  PrecomputationGridStack2D(const OccupancyGrid& grid, int branch_and_bound_depth);

  const PrecomputationGrid2D& Get(int depth_index) const {
    return precomputation_grids_[depth_index];
  }

  int max_depth() const {
    return static_cast<int>(precomputation_grids_.size()) - 1;
  }

 private:
  std::vector<PrecomputationGrid2D> precomputation_grids_;
};

}  // namespace fast_csm

#endif  // FAST_CSM_PRECOMPUTATION_GRID_H_
