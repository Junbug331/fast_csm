// Only compiled when FAST_CSM_USE_CERES=ON (CMake gates the source).
#include "ceres_refiner.h"

#include <climits>
#include <cmath>

#include <ceres/ceres.h>
#include <ceres/cubic_interpolation.h>

#include "fast_csm/occupancy_grid.h"
#include "spdlog/spdlog.h"

namespace fast_csm {
namespace {

// Adapter that presents `OccupancyGrid` to Ceres's BiCubicInterpolator as a
// 2D array of correspondence costs = (1 − probability).  The huge symmetric
// padding lets the interpolator handle out-of-bounds coordinate queries
// without branches at the call site — everything outside the real grid
// reads back as max cost (1.0).
//
// Convention (matching Cartographer's occupied_space_cost_function_2d.cc):
//     interpolator `row`    axis  ↔  world x  (cell_index[1], x-derived)
//     interpolator `column` axis  ↔  world y  (cell_index[0], y-derived)
//
// The grid's storage orders cells by (cell_index[0], cell_index[1]) —
// GetProbabilityUnchecked(a, b) uses offset = a + b * num_x_cells — so we
// pass (column - padding, row - padding) to it, not (row, column).
class GridArrayAdapter {
 public:
  enum { DATA_DIMENSION = 1 };
  static constexpr int kPadding = INT_MAX / 4;

  explicit GridArrayAdapter(const OccupancyGrid& grid) : grid_(grid) {}

  void GetValue(int row, int column, double* value) const {
    if (row < kPadding || column < kPadding ||
        row >= NumRows() - kPadding || column >= NumCols() - kPadding) {
      *value = 1.0;
      return;
    }
    const int cell_i0 = column - kPadding;  // y-derived (first)
    const int cell_i1 = row    - kPadding;  // x-derived (second)
    const float p = grid_.GetProbabilityUnchecked(cell_i0, cell_i1);
    *value = 1.0 - static_cast<double>(p);
  }

  // After the FromPoints fix, num_x_cells counts cells along world-y
  // (cell_index[0] axis) and num_y_cells along world-x (cell_index[1]).
  // Interpolator row ↔ world x → cell_index[1] → num_y_cells.
  // Interpolator col ↔ world y → cell_index[0] → num_x_cells.
  int NumRows() const { return grid_.cell_limits().num_y_cells + 2 * kPadding; }
  int NumCols() const { return grid_.cell_limits().num_x_cells + 2 * kPadding; }

 private:
  const OccupancyGrid& grid_;
};

// Minimizes sum of (1 − p(pose · b_p))² over the scan.  High probability
// (wall hit) → small residual; empty space → large residual.
class OccupiedSpaceCost {
 public:
  OccupiedSpaceCost(double scaling, const std::vector<Point2f>& scan,
                    const OccupancyGrid& grid)
      : scaling_(scaling), scan_(scan), grid_(grid) {}

  template <typename T>
  bool operator()(const T* const pose, T* residual) const {
    const T x = pose[0];
    const T y = pose[1];
    const T theta = pose[2];
    const T c = ceres::cos(theta);
    const T s = ceres::sin(theta);

    const GridArrayAdapter adapter(grid_);
    const ceres::BiCubicInterpolator<GridArrayAdapter> interp(adapter);
    const double max_x = grid_.limits().max().x();
    const double max_y = grid_.limits().max().y();
    const double res = grid_.limits().resolution();
    const double pad = static_cast<double>(GridArrayAdapter::kPadding);

    for (size_t i = 0; i < scan_.size(); ++i) {
      const T bx = T(scan_[i].x());
      const T by = T(scan_[i].y());
      const T wx = c * bx - s * by + x;
      const T wy = s * bx + c * by + y;

      // Cartographer's flipped index: row from x, col from y.
      const T row = (T(max_x) - wx) / T(res) - T(0.5) + T(pad);
      const T col = (T(max_y) - wy) / T(res) - T(0.5) + T(pad);

      T value;
      interp.Evaluate(row, col, &value);
      residual[i] = T(scaling_) * value;
    }
    return true;
  }

 private:
  const double scaling_;
  const std::vector<Point2f>& scan_;
  const OccupancyGrid& grid_;
};

}  // namespace

bool RefinePoseCeres(const OccupancyGrid& grid,
                     const std::vector<Point2f>& scan,
                     const Eigen::Isometry2d& initial,
                     const CeresRefineOptions& opts,
                     Eigen::Isometry2d* refined) {
  if (scan.empty()) return false;

  double pose[3] = {
      initial.translation().x(),
      initial.translation().y(),
      std::atan2(initial.linear()(1, 0), initial.linear()(0, 0)),
  };

  ceres::Problem problem;
  auto* cost =
      new ceres::AutoDiffCostFunction<OccupiedSpaceCost, ceres::DYNAMIC, 3>(
          new OccupiedSpaceCost(opts.occupied_space_weight, scan, grid),
          static_cast<int>(scan.size()));
  // Robust loss: Huber caps outlier influence.  Scan points that don't
  // correspond to any map feature (dynamic obstacles, sensor noise,
  // out-of-map returns) have large residuals; Huber makes their cost
  // linear above `delta` instead of quadratic, so they can't overwhelm the
  // true-inlier signal.  When delta == 0 we use plain L2 (loss = nullptr).
  ceres::LossFunction* loss =
      (opts.huber_delta > 0.0) ? new ceres::HuberLoss(opts.huber_delta)
                               : nullptr;
  problem.AddResidualBlock(cost, loss, pose);

  ceres::Solver::Options solver_opts;
  solver_opts.max_num_iterations = opts.max_iterations;
  solver_opts.linear_solver_type = ceres::DENSE_QR;
  solver_opts.minimizer_progress_to_stdout = false;
  solver_opts.logging_type = ceres::SILENT;
  solver_opts.num_threads = 1;

  ceres::Solver::Summary summary;
  ceres::Solve(solver_opts, &problem, &summary);

  *refined = Eigen::Isometry2d::Identity();
  refined->linear() = Eigen::Rotation2Dd(pose[2]).toRotationMatrix();
  refined->translation() = Eigen::Vector2d(pose[0], pose[1]);
  return summary.IsSolutionUsable();
}

}  // namespace fast_csm
