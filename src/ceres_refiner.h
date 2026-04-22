#ifndef FAST_CSM_INTERNAL_CERES_REFINER_H_
#define FAST_CSM_INTERNAL_CERES_REFINER_H_

// Private (library-internal) header — not installed.  Do not include from
// public headers.  Only compiled and linked when FAST_CSM_USE_CERES=ON.

#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "fast_csm/types.h"

namespace fast_csm {

class OccupancyGrid;

// Refines `initial` pose (typically the branch-and-bound winner) with Ceres
// nonlinear least squares over the bicubically-interpolated probability
// grid.  Returns true iff the solver produced a usable solution.
bool RefinePoseCeres(const OccupancyGrid& grid,
                     const std::vector<Point2f>& scan,
                     const Eigen::Isometry2d& initial,
                     const CeresRefineOptions& options,
                     Eigen::Isometry2d* refined);

}  // namespace fast_csm

#endif  // FAST_CSM_INTERNAL_CERES_REFINER_H_
