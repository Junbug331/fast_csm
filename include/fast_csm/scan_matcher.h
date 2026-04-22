#ifndef FAST_CSM_SCAN_MATCHER_H_
#define FAST_CSM_SCAN_MATCHER_H_

#include <memory>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "fast_csm/types.h"

namespace fast_csm {

class OccupancyGrid;
class PrecomputationGrid2D;
class PrecomputationGridStack2D;

using DiscreteScan2D = std::vector<Eigen::Array2i>;

// Describes the search space.  Mirrors Cartographer's SearchParameters.
struct SearchParameters {
  struct LinearBounds {
    int min_x;
    int max_x;
    int min_y;
    int max_y;
  };

  SearchParameters(double linear_search_window, double angular_search_window,
                   const std::vector<Point2f>& scan, double resolution,
                   double max_range_override = 0.0,
                   double angular_step_override = 0.0);

  SearchParameters(int num_linear_perturbations, int num_angular_perturbations,
                   double angular_perturbation_step_size, double resolution);

  // Tightens the per-scan linear bounds so no scan point falls outside the
  // grid for any considered translation.
  void ShrinkToFit(const std::vector<DiscreteScan2D>& scans,
                   const CellLimits& cell_limits);

  int num_angular_perturbations = 0;
  double angular_perturbation_step_size = 0.0;
  double resolution = 0.0;
  int num_scans = 0;
  std::vector<LinearBounds> linear_bounds;
};

// A possible solution in the search space.  x, y, orientation are expressed
// *relative to the initial pose* (Cartographer convention).
//
// The apparent x/y flip is intentional — see types.h.
struct Candidate2D {
  Candidate2D(int scan_idx, int x_off, int y_off, const SearchParameters& sp)
      : scan_index(scan_idx),
        x_index_offset(x_off),
        y_index_offset(y_off),
        x(-y_off * sp.resolution),
        y(-x_off * sp.resolution),
        orientation((scan_idx - sp.num_angular_perturbations) *
                    sp.angular_perturbation_step_size) {}

  int scan_index = 0;
  int x_index_offset = 0;
  int y_index_offset = 0;

  double x = 0.0;
  double y = 0.0;
  double orientation = 0.0;

  float score = 0.f;

  bool operator<(const Candidate2D& o) const { return score < o.score; }
  bool operator>(const Candidate2D& o) const { return score > o.score; }
};

std::vector<std::vector<Point2f>> GenerateRotatedScans(
    const std::vector<Point2f>& scan, const SearchParameters& sp);

std::vector<DiscreteScan2D> DiscretizeScans(
    const MapLimits& limits,
    const std::vector<std::vector<Point2f>>& scans,
    const Eigen::Translation2f& initial_translation);

// Branch-and-bound scan matcher against a pre-built occupancy grid.
//
// The returned Isometry2d is `w_T_b` in the prompt's convention:
//     w_p = w_T_b · b_p
// i.e., applying it to a body-frame point yields its world-frame expression.
class FastCorrelativeScanMatcher2D {
 public:
  FastCorrelativeScanMatcher2D(const OccupancyGrid& grid,
                               const MatchOptions& options);
  ~FastCorrelativeScanMatcher2D();

  FastCorrelativeScanMatcher2D(const FastCorrelativeScanMatcher2D&) = delete;
  FastCorrelativeScanMatcher2D& operator=(const FastCorrelativeScanMatcher2D&) = delete;

  // Aligns `scan` within the configured search window around `initial_pose`.
  // Returns true iff a candidate with score strictly greater than
  // options.min_score was found.
  bool Match(const Eigen::Isometry2d& initial_pose,
             const std::vector<Point2f>& scan,
             float* score, Eigen::Isometry2d* w_T_b) const;

  // Aligns `scan` over the full grid and ±π orientation range.  Use this for
  // global ("robot is anywhere") localization.
  bool MatchFullSubmap(const std::vector<Point2f>& scan,
                       float* score, Eigen::Isometry2d* w_T_b) const;

 private:
  bool MatchWithSearchParameters(
      SearchParameters sp, const Eigen::Isometry2d& initial_pose,
      const std::vector<Point2f>& scan,
      float* score, Eigen::Isometry2d* w_T_b) const;

  std::vector<Candidate2D> ComputeLowestResolutionCandidates(
      const std::vector<DiscreteScan2D>& discrete_scans,
      const SearchParameters& sp) const;

  std::vector<Candidate2D> GenerateLowestResolutionCandidates(
      const SearchParameters& sp) const;

  void ScoreCandidates(const PrecomputationGrid2D& precomp,
                       const std::vector<DiscreteScan2D>& discrete_scans,
                       const SearchParameters& sp,
                       std::vector<Candidate2D>* candidates) const;

  Candidate2D BranchAndBound(const std::vector<DiscreteScan2D>& discrete_scans,
                             const SearchParameters& sp,
                             const std::vector<Candidate2D>& candidates,
                             int candidate_depth, float min_score) const;

  MatchOptions options_;
  MapLimits limits_;
  std::unique_ptr<PrecomputationGridStack2D> precomputation_stack_;
};

}  // namespace fast_csm

#endif  // FAST_CSM_SCAN_MATCHER_H_
