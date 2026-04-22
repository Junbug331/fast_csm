#ifndef FAST_CSM_TYPES_H_
#define FAST_CSM_TYPES_H_

// Grid coordinate convention (ported verbatim from Cartographer)
// ----------------------------------------------------------------------------
// The occupancy grid uses a row-major layout where *both* axes are flipped
// relative to the world (x, y):
//
//     cell_index[0] grows as world y decreases
//     cell_index[1] grows as world x decreases
//
//     cell_index (0, 0)    <->  world ≈ (max_.x(), max_.y()) (upper-right corner)
//     cell_index (R, C)    <->  world ≈ (max_.x() - C*res - 0.5*res,
//                                        max_.y() - R*res - 0.5*res)
//
// This is what makes Candidate2D's translation look "flipped":
//     candidate.x = -y_index_offset * resolution
//     candidate.y = -x_index_offset * resolution
//
// The signs are correct *because of* the flipped convention.  Do not "fix"
// them in isolation; the translation algebra is internally consistent across
// GetCellIndex, DiscretizeScans, and Candidate2D.  The conversion to the
// user's `w_T_b` convention happens at the matcher's public boundary.
// ----------------------------------------------------------------------------

#include <cmath>
#include <utility>
#include <vector>

#include <Eigen/Core>

namespace fast_csm {

using Point2f = Eigen::Vector2f;

struct CellLimits {
  CellLimits() = default;
  CellLimits(int nx, int ny) : num_x_cells(nx), num_y_cells(ny) {}

  int num_x_cells = 0;
  int num_y_cells = 0;
};

class MapLimits {
 public:
  MapLimits(double resolution, Eigen::Vector2d max, CellLimits cell_limits)
      : resolution_(resolution), max_(std::move(max)), cell_limits_(cell_limits) {}

  double resolution() const { return resolution_; }
  const Eigen::Vector2d& max() const { return max_; }
  const CellLimits& cell_limits() const { return cell_limits_; }

  Eigen::Array2i GetCellIndex(const Eigen::Vector2f& point) const {
    return Eigen::Array2i(
        static_cast<int>(std::lround((max_.y() - point.y()) / resolution_ - 0.5)),
        static_cast<int>(std::lround((max_.x() - point.x()) / resolution_ - 0.5)));
  }

  Eigen::Vector2f GetCellCenter(const Eigen::Array2i& cell_index) const {
    return Eigen::Vector2f(
        static_cast<float>(max_.x() - resolution_ * (cell_index[1] + 0.5)),
        static_cast<float>(max_.y() - resolution_ * (cell_index[0] + 0.5)));
  }

  bool Contains(const Eigen::Array2i& cell_index) const {
    return cell_index[0] >= 0 && cell_index[1] >= 0 &&
           cell_index[0] < cell_limits_.num_x_cells &&
           cell_index[1] < cell_limits_.num_y_cells;
  }

 private:
  double resolution_;
  Eigen::Vector2d max_;
  CellLimits cell_limits_;
};

// Options for the optional Ceres-based pose refinement.  Refinement takes
// the branch-and-bound solution as an initial guess and polishes it with
// nonlinear least squares over the bicubically-interpolated probability
// grid, yielding sub-cell / sub-angular-step precision.
//
// Only consulted when the library is built with `FAST_CSM_USE_CERES=ON`.
// If the library is built without Ceres and `enabled=true`, Register() logs
// a warning and leaves `w_T_b_refined` equal to `w_T_b`.
struct CeresRefineOptions {
  bool enabled = false;
  int  max_iterations = 20;
  double occupied_space_weight = 1.0;

  // A separate blurred grid is built just for refinement, with a LARGER
  // sigma than the B&B grid so LM sees a smoother cost surface with fewer
  // local minima between cell centers.  5 cells (~0.25 m at default res)
  // is a good default — big enough to average over a voxel downsample's
  // quantization, small enough to retain directional gradient near walls.
  float  refine_blur_sigma_cells = 5.0f;

  // Robust loss for LM residuals (ceres::HuberLoss).  Residuals below
  // `huber_delta` are treated with ordinary L2 cost; above it, cost grows
  // linearly.  This keeps outlier scan points (dynamic obstacles, LiDAR
  // noise, glass/mirror returns) from dominating the refinement.
  //
  // 0 → plain L2 loss (no robustification).  0.3–0.5 is a reasonable
  // default for residuals in [0, 1] (our cost is scaled correspondence cost).
  double huber_delta = 0.0;

  // Inlier gate applied to scan points *before* refinement: transform each
  // scan point by the B&B pose, look up the blurred grid probability, drop
  // those below this threshold.  Points that correspond to no map feature
  // (dynamic objects, out-of-map scans, ghost returns) are filtered out so
  // the LM solve isn't polluted.
  //
  // 0 → keep all points (no filtering).  0.1–0.2 works well for real LiDAR.
  float inlier_threshold = 0.0f;
};

struct MatchOptions {
  // Grid resolution in meters per cell.
  double resolution = 0.05;

  // Branch-and-bound precomputation stack depth.  Level d stores the max
  // probability over a (2^d × 2^d) cell window; coarsest level is (depth-1).
  int branch_and_bound_depth = 7;

  // Minimum acceptable matching score in [0, 1].  Matches with score
  // <= min_score are pruned / rejected.
  float min_score = 0.3f;

  // Gaussian blur sigma (in cells) applied to the binary occupancy grid
  // before building the precomputation stack.  Required so that coarse-level
  // max-pooled upper bounds are tight — flat binary grids produce loose
  // bounds and branch-and-bound degenerates to exhaustive search.
  //
  // Scale with `scan_voxel_size`: the blur radius should be at least as wide
  // as the worst-case miss distance between a voxel-downsampled scan point
  // and the nearest wall cell (≈ voxel_size / 2).  The default 2.5 cells
  // (~0.125 m at 0.05 m resolution) matches the default voxel fallback of
  // 4 * resolution.
  float gaussian_sigma_cells = 2.5f;

  // Half-widths of the search window for Match().  Ignored by MatchFullSubmap
  // which always searches the full grid and all 360° of orientation.
  double linear_search_window = 7.0;                     // meters, ±
  double angular_search_window = 3.14159265358979323846; // radians, ±π

  // Upper bound on scan-point range in meters.  Used to compute the angular
  // step Δθ = acos(1 − res² / (2·max_range²)).  If <= 0, inferred from the
  // scan as `max ‖b_p‖`.
  double max_range = 0.0;

  // Explicit override for the angular perturbation step size in radians.
  // If <= 0, the step is computed from `resolution` and `max_range` via the
  // Cartographer formula.  Set this to coarsen the angular search and trade
  // precision for speed (e.g. 0.01 rad ≈ 0.57° — still well within typical
  // sub-degree tolerances, and ~5× faster than the default step for a
  // ~20 m-range scan).
  double angular_step_size_override = 0.0;

  // Voxel downsample size for the body-frame scan (meters).  If <= 0, the
  // library uses `resolution`.  At voxel == resolution, multiple points in a
  // voxel map to the same discrete cell anyway, so downsampling is free.
  double scan_voxel_size = 0.0;

  // Optional post-B&B nonlinear refinement (see CeresRefineOptions above).
  CeresRefineOptions ceres_refine;
};

}  // namespace fast_csm

#endif  // FAST_CSM_TYPES_H_
