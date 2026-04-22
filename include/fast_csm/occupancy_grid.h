#ifndef FAST_CSM_OCCUPANCY_GRID_H_
#define FAST_CSM_OCCUPANCY_GRID_H_

#include <utility>
#include <vector>

#include <Eigen/Core>

#include "fast_csm/types.h"

namespace fast_csm {

// A 2D grid of probability values in [0, 1].  Built by rasterizing a w-frame
// point cloud into cells, then optionally Gaussian-blurred to produce a
// smooth scoring surface for branch-and-bound.
//
// Uses the Cartographer-style flipped row-major indexing documented at the
// top of types.h.  Memory layout: offset = cell_index[0] + cell_index[1] * nx.
class OccupancyGrid {
 public:
  // Rasterizes `w_points` into a binary 0/1 grid at `resolution`.  The grid's
  // bounding box is padded by `padding_cells` on each side so that subsequent
  // blurring does not lose probability mass at the edges.
  static OccupancyGrid FromPoints(const std::vector<Point2f>& w_points,
                                  double resolution,
                                  int padding_cells = 5);

  // In-place separable Gaussian blur with standard deviation `sigma_cells`.
  // A sigma of 0 is a no-op.
  void GaussianBlur(float sigma_cells);

  const MapLimits& limits() const { return limits_; }
  const CellLimits& cell_limits() const { return limits_.cell_limits(); }

  // Probability ∈ [0, 1] at `cell_index`, or 0 when out of bounds.
  float GetProbability(const Eigen::Array2i& cell_index) const {
    if (!limits_.Contains(cell_index)) return 0.f;
    return cells_[Offset(cell_index[0], cell_index[1])];
  }

  // Unchecked access by (x_index, y_index).  Used internally by the
  // precomputation grid constructor, which iterates in-bounds.
  float GetProbabilityUnchecked(int x_index, int y_index) const {
    return cells_[Offset(x_index, y_index)];
  }

 private:
  OccupancyGrid(MapLimits limits, std::vector<float> cells)
      : limits_(std::move(limits)), cells_(std::move(cells)) {}

  int Offset(int x_index, int y_index) const {
    return x_index + y_index * limits_.cell_limits().num_x_cells;
  }

  MapLimits limits_;
  std::vector<float> cells_;
};

}  // namespace fast_csm

#endif  // FAST_CSM_OCCUPANCY_GRID_H_
