#include "fast_csm/scan_matcher.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_set>

#include "fast_csm/occupancy_grid.h"
#include "fast_csm/precomputation_grid.h"

#include "spdlog/spdlog.h"

namespace fast_csm {
namespace {

constexpr double kPi = 3.14159265358979323846;

// De-duplicates scan points at voxel resolution.  Since discretization later
// maps (x, y) to integer cell indices, two points in the same voxel cannot
// contribute new information — keeping one per voxel is exact for the cell
// values but cuts work proportionally to the duplication rate.
std::vector<Point2f> VoxelDownsample(const std::vector<Point2f>& scan,
                                     double voxel) {
  if (voxel <= 0.0 || scan.empty()) return scan;
  const double inv = 1.0 / voxel;
  std::unordered_set<uint64_t> seen;
  seen.reserve(scan.size());
  std::vector<Point2f> out;
  out.reserve(scan.size());
  for (const auto& p : scan) {
    const int64_t ix = static_cast<int64_t>(std::floor(p.x() * inv));
    const int64_t iy = static_cast<int64_t>(std::floor(p.y() * inv));
    // Bias by 2^31 so small negatives don't alias with small positives when
    // packed into a 32-bit half.
    const uint64_t ux = static_cast<uint64_t>(ix + (1LL << 31));
    const uint64_t uy = static_cast<uint64_t>(iy + (1LL << 31));
    const uint64_t key = (ux << 32) | (uy & 0xFFFFFFFFULL);
    if (seen.insert(key).second) {
      out.push_back(p);
    }
  }
  return out;
}

}  // namespace

SearchParameters::SearchParameters(double linear_search_window,
                                   double angular_search_window,
                                   const std::vector<Point2f>& scan,
                                   double res, double max_range_override,
                                   double angular_step_override)
    : resolution(res) {
  if (angular_step_override > 0.0) {
    angular_perturbation_step_size = angular_step_override;
  } else {
    double max_scan_range = 3.0 * resolution;
    if (max_range_override > 0.0) {
      max_scan_range = std::max(max_scan_range, max_range_override);
    } else {
      for (const auto& p : scan) {
        const double r = std::hypot(static_cast<double>(p.x()),
                                    static_cast<double>(p.y()));
        if (r > max_scan_range) max_scan_range = r;
      }
    }
    const double safety = 1.0 - 1e-3;
    angular_perturbation_step_size = safety * std::acos(
        1.0 - (resolution * resolution) /
                  (2.0 * max_scan_range * max_scan_range));
  }
  num_angular_perturbations = static_cast<int>(
      std::ceil(angular_search_window / angular_perturbation_step_size));
  num_scans = 2 * num_angular_perturbations + 1;

  const int num_lin =
      static_cast<int>(std::ceil(linear_search_window / resolution));
  linear_bounds.reserve(num_scans);
  for (int i = 0; i < num_scans; ++i) {
    linear_bounds.push_back(
        LinearBounds{-num_lin, num_lin, -num_lin, num_lin});
  }
}

SearchParameters::SearchParameters(int num_linear_perturbations,
                                   int num_angular_perturbations_in,
                                   double angular_step, double res)
    : num_angular_perturbations(num_angular_perturbations_in),
      angular_perturbation_step_size(angular_step),
      resolution(res),
      num_scans(2 * num_angular_perturbations_in + 1) {
  linear_bounds.reserve(num_scans);
  for (int i = 0; i < num_scans; ++i) {
    linear_bounds.push_back(LinearBounds{
        -num_linear_perturbations, num_linear_perturbations,
        -num_linear_perturbations, num_linear_perturbations});
  }
}

void SearchParameters::ShrinkToFit(const std::vector<DiscreteScan2D>& scans,
                                   const CellLimits& cell_limits) {
  assert(static_cast<int>(scans.size()) == num_scans);
  assert(static_cast<int>(linear_bounds.size()) == num_scans);
  for (int i = 0; i < num_scans; ++i) {
    Eigen::Array2i min_bound = Eigen::Array2i::Zero();
    Eigen::Array2i max_bound = Eigen::Array2i::Zero();
    for (const auto& xy : scans[i]) {
      min_bound = min_bound.min(-xy);
      max_bound = max_bound.max(
          Eigen::Array2i(cell_limits.num_x_cells - 1,
                         cell_limits.num_y_cells - 1) - xy);
    }
    linear_bounds[i].min_x = std::max(linear_bounds[i].min_x, min_bound.x());
    linear_bounds[i].max_x = std::min(linear_bounds[i].max_x, max_bound.x());
    linear_bounds[i].min_y = std::max(linear_bounds[i].min_y, min_bound.y());
    linear_bounds[i].max_y = std::min(linear_bounds[i].max_y, max_bound.y());
  }
}

std::vector<std::vector<Point2f>> GenerateRotatedScans(
    const std::vector<Point2f>& scan, const SearchParameters& sp) {
  std::vector<std::vector<Point2f>> out;
  out.reserve(sp.num_scans);

  double delta = -sp.num_angular_perturbations *
                 sp.angular_perturbation_step_size;
  for (int i = 0; i < sp.num_scans;
       ++i, delta += sp.angular_perturbation_step_size) {
    const float c = static_cast<float>(std::cos(delta));
    const float s = static_cast<float>(std::sin(delta));
    std::vector<Point2f> rotated;
    rotated.reserve(scan.size());
    for (const auto& p : scan) {
      rotated.emplace_back(c * p.x() - s * p.y(), s * p.x() + c * p.y());
    }
    out.push_back(std::move(rotated));
  }
  return out;
}

std::vector<DiscreteScan2D> DiscretizeScans(
    const MapLimits& limits,
    const std::vector<std::vector<Point2f>>& scans,
    const Eigen::Translation2f& initial_translation) {
  std::vector<DiscreteScan2D> out;
  out.reserve(scans.size());
  for (const auto& scan : scans) {
    DiscreteScan2D d;
    d.reserve(scan.size());
    for (const auto& p : scan) {
      const Eigen::Vector2f q = initial_translation * p;
      d.push_back(limits.GetCellIndex(q));
    }
    out.push_back(std::move(d));
  }
  return out;
}

FastCorrelativeScanMatcher2D::FastCorrelativeScanMatcher2D(
    const OccupancyGrid& grid, const MatchOptions& options)
    : options_(options),
      limits_(grid.limits()),
      precomputation_stack_(std::make_unique<PrecomputationGridStack2D>(
          grid, options.branch_and_bound_depth)) {}

FastCorrelativeScanMatcher2D::~FastCorrelativeScanMatcher2D() = default;

bool FastCorrelativeScanMatcher2D::Match(
    const Eigen::Isometry2d& initial_pose,
    const std::vector<Point2f>& scan,
    float* score, Eigen::Isometry2d* w_T_b) const {
  // Fallback voxel size: 4 * grid resolution (≈0.20 m at the default 0.05 m
  // grid).  The default of `resolution` only dedupes points that literally
  // coincide in a cell, which for a map-scale cloud (tens of thousands of
  // points) barely reduces work.  A coarser default brings scan size down to
  // the O(1k) points that branch-and-bound is tuned for.  Callers with a
  // sparse LiDAR scan should set `scan_voxel_size` explicitly.
  const double voxel = options_.scan_voxel_size > 0.0
                           ? options_.scan_voxel_size
                           : 4.0 * limits_.resolution();
  const std::vector<Point2f> downsampled = VoxelDownsample(scan, voxel);
  spdlog::debug("Match: scan {} -> {} points after voxel downsample ({:.3f} m)",
                scan.size(), downsampled.size(), voxel);

  SearchParameters sp(options_.linear_search_window,
                      options_.angular_search_window, downsampled,
                      limits_.resolution(), options_.max_range,
                      options_.angular_step_size_override);
  return MatchWithSearchParameters(std::move(sp), initial_pose, downsampled,
                                   score, w_T_b);
}

bool FastCorrelativeScanMatcher2D::MatchFullSubmap(
    const std::vector<Point2f>& scan,
    float* score, Eigen::Isometry2d* w_T_b) const {
  // Fallback voxel size: 4 * grid resolution (≈0.20 m at the default 0.05 m
  // grid).  The default of `resolution` only dedupes points that literally
  // coincide in a cell, which for a map-scale cloud (tens of thousands of
  // points) barely reduces work.  A coarser default brings scan size down to
  // the O(1k) points that branch-and-bound is tuned for.  Callers with a
  // sparse LiDAR scan should set `scan_voxel_size` explicitly.
  const double voxel = options_.scan_voxel_size > 0.0
                           ? options_.scan_voxel_size
                           : 4.0 * limits_.resolution();
  const std::vector<Point2f> downsampled = VoxelDownsample(scan, voxel);
  spdlog::info("MatchFullSubmap: scan {} -> {} points after voxel downsample "
               "({:.3f} m)", scan.size(), downsampled.size(), voxel);

  SearchParameters sp(1e6 * limits_.resolution(), kPi, downsampled,
                      limits_.resolution(), options_.max_range,
                      options_.angular_step_size_override);

  // Center of the grid: Cartographer uses max() - 0.5*res*(num_y, num_x).
  Eigen::Isometry2d center = Eigen::Isometry2d::Identity();
  center.translation().x() = limits_.max().x() -
      0.5 * limits_.resolution() * limits_.cell_limits().num_y_cells;
  center.translation().y() = limits_.max().y() -
      0.5 * limits_.resolution() * limits_.cell_limits().num_x_cells;

  spdlog::info("MatchFullSubmap: num_scans = {}, angular_step = {:.5f} rad "
               "({:.4f} deg), lowest-res step = {} cells",
               sp.num_scans, sp.angular_perturbation_step_size,
               sp.angular_perturbation_step_size * 180.0 / kPi,
               1 << precomputation_stack_->max_depth());

  return MatchWithSearchParameters(std::move(sp), center, downsampled,
                                   score, w_T_b);
}

bool FastCorrelativeScanMatcher2D::MatchWithSearchParameters(
    SearchParameters sp, const Eigen::Isometry2d& initial_pose,
    const std::vector<Point2f>& scan,
    float* score, Eigen::Isometry2d* w_T_b) const {
  assert(score != nullptr);
  assert(w_T_b != nullptr);

  const double initial_angle = std::atan2(initial_pose.linear()(1, 0),
                                          initial_pose.linear()(0, 0));

  // Pre-rotate the scan by the initial orientation so subsequent per-scan
  // rotations are delta rotations around it.
  std::vector<Point2f> oriented_scan;
  oriented_scan.reserve(scan.size());
  {
    const float c = static_cast<float>(std::cos(initial_angle));
    const float s = static_cast<float>(std::sin(initial_angle));
    for (const auto& p : scan) {
      oriented_scan.emplace_back(c * p.x() - s * p.y(),
                                 s * p.x() + c * p.y());
    }
  }

  const auto rotated_scans = GenerateRotatedScans(oriented_scan, sp);
  const Eigen::Translation2f initial_t(
      static_cast<float>(initial_pose.translation().x()),
      static_cast<float>(initial_pose.translation().y()));
  auto discrete_scans = DiscretizeScans(limits_, rotated_scans, initial_t);
  sp.ShrinkToFit(discrete_scans, limits_.cell_limits());

  const auto lowest =
      ComputeLowestResolutionCandidates(discrete_scans, sp);
  const Candidate2D best =
      BranchAndBound(discrete_scans, sp, lowest,
                     precomputation_stack_->max_depth(), options_.min_score);

  if (best.score > options_.min_score) {
    *score = best.score;
    const double final_angle = initial_angle + best.orientation;
    Eigen::Isometry2d out = Eigen::Isometry2d::Identity();
    out.linear() = Eigen::Rotation2Dd(final_angle).toRotationMatrix();
    out.translation().x() = initial_pose.translation().x() + best.x;
    out.translation().y() = initial_pose.translation().y() + best.y;
    *w_T_b = out;
    return true;
  }
  return false;
}

std::vector<Candidate2D>
FastCorrelativeScanMatcher2D::GenerateLowestResolutionCandidates(
    const SearchParameters& sp) const {
  const int step = 1 << precomputation_stack_->max_depth();

  int total = 0;
  for (int s = 0; s < sp.num_scans; ++s) {
    const int nx = (sp.linear_bounds[s].max_x -
                    sp.linear_bounds[s].min_x + step) / step;
    const int ny = (sp.linear_bounds[s].max_y -
                    sp.linear_bounds[s].min_y + step) / step;
    total += nx * ny;
  }

  std::vector<Candidate2D> out;
  out.reserve(total);
  for (int s = 0; s < sp.num_scans; ++s) {
    for (int x = sp.linear_bounds[s].min_x;
         x <= sp.linear_bounds[s].max_x; x += step) {
      for (int y = sp.linear_bounds[s].min_y;
           y <= sp.linear_bounds[s].max_y; y += step) {
        out.emplace_back(s, x, y, sp);
      }
    }
  }
  return out;
}

void FastCorrelativeScanMatcher2D::ScoreCandidates(
    const PrecomputationGrid2D& precomp,
    const std::vector<DiscreteScan2D>& discrete_scans,
    const SearchParameters& /*sp*/,
    std::vector<Candidate2D>* candidates) const {
  const int n = static_cast<int>(candidates->size());
  // Parallelize only when the batch is large enough for the fork/join
  // overhead to be amortized.  Small batches (BranchAndBound's 4-child
  // expansions) stay single-threaded.
#pragma omp parallel for schedule(static) if(n >= 256)
  for (int i = 0; i < n; ++i) {
    Candidate2D& c = (*candidates)[i];
    int sum = 0;
    for (const auto& xy : discrete_scans[c.scan_index]) {
      const Eigen::Array2i proposed(xy.x() + c.x_index_offset,
                                    xy.y() + c.y_index_offset);
      sum += precomp.GetValue(proposed);
    }
    c.score = precomp.ToScore(
        sum / static_cast<float>(discrete_scans[c.scan_index].size()));
  }
  std::sort(candidates->begin(), candidates->end(),
            std::greater<Candidate2D>());
}

std::vector<Candidate2D>
FastCorrelativeScanMatcher2D::ComputeLowestResolutionCandidates(
    const std::vector<DiscreteScan2D>& discrete_scans,
    const SearchParameters& sp) const {
  auto candidates = GenerateLowestResolutionCandidates(sp);
  ScoreCandidates(
      precomputation_stack_->Get(precomputation_stack_->max_depth()),
      discrete_scans, sp, &candidates);
  return candidates;
}

Candidate2D FastCorrelativeScanMatcher2D::BranchAndBound(
    const std::vector<DiscreteScan2D>& discrete_scans,
    const SearchParameters& sp,
    const std::vector<Candidate2D>& candidates,
    int candidate_depth, float min_score) const {
  if (candidate_depth == 0) {
    return *candidates.begin();
  }

  Candidate2D best(0, 0, 0, sp);
  best.score = min_score;
  for (const auto& c : candidates) {
    if (c.score <= min_score) break;

    std::vector<Candidate2D> children;
    const int half = 1 << (candidate_depth - 1);
    for (int dx : {0, half}) {
      if (c.x_index_offset + dx > sp.linear_bounds[c.scan_index].max_x) break;
      for (int dy : {0, half}) {
        if (c.y_index_offset + dy > sp.linear_bounds[c.scan_index].max_y) break;
        children.emplace_back(c.scan_index,
                              c.x_index_offset + dx,
                              c.y_index_offset + dy, sp);
      }
    }
    ScoreCandidates(precomputation_stack_->Get(candidate_depth - 1),
                    discrete_scans, sp, &children);
    best = std::max(best,
                    BranchAndBound(discrete_scans, sp, children,
                                   candidate_depth - 1, best.score));
  }
  return best;
}

}  // namespace fast_csm
