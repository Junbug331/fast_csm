#include "fast_csm/occupancy_grid.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fast_csm {

OccupancyGrid OccupancyGrid::FromPoints(const std::vector<Point2f>& w_points,
                                        double resolution,
                                        int padding_cells) {
  if (w_points.empty()) {
    throw std::runtime_error("OccupancyGrid::FromPoints: empty point cloud");
  }
  if (resolution <= 0.0) {
    throw std::runtime_error("OccupancyGrid::FromPoints: resolution must be > 0");
  }

  float min_x = std::numeric_limits<float>::infinity();
  float min_y = std::numeric_limits<float>::infinity();
  float max_x = -std::numeric_limits<float>::infinity();
  float max_y = -std::numeric_limits<float>::infinity();
  for (const auto& p : w_points) {
    if (p.x() < min_x) min_x = p.x();
    if (p.y() < min_y) min_y = p.y();
    if (p.x() > max_x) max_x = p.x();
    if (p.y() > max_y) max_y = p.y();
  }

  const double pad = padding_cells * resolution;
  const double lo_x = static_cast<double>(min_x) - pad;
  const double lo_y = static_cast<double>(min_y) - pad;
  const double hi_x = static_cast<double>(max_x) + pad;
  const double hi_y = static_cast<double>(max_y) + pad;

  // Cartographer convention: cell_index[0] is derived from world y (see
  // MapLimits::GetCellIndex) and is bounded by num_x_cells — so num_x_cells
  // must count cells along the *y* direction.  Likewise num_y_cells counts
  // along the *x* direction.  The field names are historical/confusing, but
  // the numerical relation has to match or rasterization drops half the
  // grid and the Ceres refinement cost landscape is truncated.
  const int num_x_cells =
      static_cast<int>(std::ceil((hi_y - lo_y) / resolution)) + 1;
  const int num_y_cells =
      static_cast<int>(std::ceil((hi_x - lo_x) / resolution)) + 1;

  // `max` is the upper-right *corner* of the grid; cell (0, 0) centers at
  // (max.x - 0.5*res, max.y - 0.5*res).
  const Eigen::Vector2d world_max(hi_x + 0.5 * resolution,
                                  hi_y + 0.5 * resolution);

  MapLimits limits(resolution, world_max,
                   CellLimits(num_x_cells, num_y_cells));

  std::vector<float> cells(static_cast<size_t>(num_x_cells) *
                               static_cast<size_t>(num_y_cells),
                           0.f);

  for (const auto& p : w_points) {
    const Eigen::Array2i idx = limits.GetCellIndex(p);
    if (limits.Contains(idx)) {
      cells[idx[0] + idx[1] * num_x_cells] = 1.f;
    }
  }

  return OccupancyGrid(std::move(limits), std::move(cells));
}

void OccupancyGrid::GaussianBlur(float sigma_cells) {
  if (sigma_cells <= 0.f) return;

  // Max-splat (distance-transform-style) "blur": each occupied cell splats an
  // *unnormalized* Gaussian exp(-d^2 / 2*sigma^2) onto its neighborhood, and
  // each output cell takes the max over all splats it received.
  //
  // A conventional sum-normalized convolution would not work here: an
  // isolated wall cell (peak = 1.0) would blur to a peak of ~1/(2*pi*sigma^2),
  // and even a 1-cell-thick wall only partially recovers along its length.
  // Max-splat preserves the peak (1.0 on wall, smooth falloff away from it),
  // which is what we need for the scan-match score to be meaningful.
  const int radius = std::max(1, static_cast<int>(std::ceil(3.f * sigma_cells)));
  const int k_size = 2 * radius + 1;
  const float two_s2 = 2.f * sigma_cells * sigma_cells;

  std::vector<float> kernel2d(static_cast<size_t>(k_size) * k_size);
  for (int dy = -radius; dy <= radius; ++dy) {
    for (int dx = -radius; dx <= radius; ++dx) {
      const float d2 = static_cast<float>(dx * dx + dy * dy);
      kernel2d[(dy + radius) * k_size + (dx + radius)] = std::exp(-d2 / two_s2);
    }
  }

  // Cartographer axis convention (see FromPoints above): `num_x_cells` is the
  // count along axis 0 (y-derived), `num_y_cells` is the count along axis 1
  // (x-derived).  We iterate in the axis-1-outer / axis-0-inner order that
  // matches the memory stride: offset = axis0 + axis1 * num_x_cells.
  const int n0 = limits_.cell_limits().num_x_cells;
  const int n1 = limits_.cell_limits().num_y_cells;

  std::vector<float> blurred(cells_.size(), 0.f);
  for (int i1 = 0; i1 < n1; ++i1) {
    for (int i0 = 0; i0 < n0; ++i0) {
      const float src = cells_[i0 + i1 * n0];
      if (src <= 0.f) continue;
      for (int d1 = -radius; d1 <= radius; ++d1) {
        const int j1 = i1 + d1;
        if (j1 < 0 || j1 >= n1) continue;
        for (int d0 = -radius; d0 <= radius; ++d0) {
          const int j0 = i0 + d0;
          if (j0 < 0 || j0 >= n0) continue;
          const float v = src * kernel2d[(d1 + radius) * k_size + (d0 + radius)];
          float& dst = blurred[j0 + j1 * n0];
          if (v > dst) dst = v;
        }
      }
    }
  }
  cells_ = std::move(blurred);
}

}  // namespace fast_csm
