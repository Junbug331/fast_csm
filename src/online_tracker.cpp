#include "fast_csm/online_tracker.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_set>

#include "spdlog/spdlog.h"
#include "spdlog/stopwatch.h"

#ifdef FAST_CSM_USE_CERES
#include "ceres_refiner.h"
#endif

namespace fast_csm {
namespace {

std::vector<Point2f> ToFloatPoints(const std::vector<Eigen::Vector2d>& v) {
  std::vector<Point2f> out;
  out.reserve(v.size());
  for (const auto& p : v) {
    out.emplace_back(static_cast<float>(p.x()), static_cast<float>(p.y()));
  }
  return out;
}

// Voxel-downsample a scan to one representative per voxel (matches the
// matcher's internal downsample so Ceres sees the same point set).
std::vector<Point2f> VoxelDownsample(const std::vector<Point2f>& scan,
                                     double voxel) {
  if (voxel <= 0.0 || scan.empty()) return scan;
  std::unordered_set<uint64_t> seen;
  seen.reserve(scan.size());
  std::vector<Point2f> out;
  out.reserve(scan.size());
  const double inv = 1.0 / voxel;
  for (const auto& p : scan) {
    const int64_t ix = static_cast<int64_t>(std::floor(p.x() * inv));
    const int64_t iy = static_cast<int64_t>(std::floor(p.y() * inv));
    const uint64_t ux = static_cast<uint64_t>(ix + (1LL << 31));
    const uint64_t uy = static_cast<uint64_t>(iy + (1LL << 31));
    const uint64_t key = (ux << 32) | (uy & 0xFFFFFFFFULL);
    if (seen.insert(key).second) out.push_back(p);
  }
  return out;
}

}  // namespace

OnlineLocalTracker::OnlineLocalTracker() = default;
OnlineLocalTracker::~OnlineLocalTracker() = default;

void OnlineLocalTracker::Init(const std::vector<Eigen::Vector2d>& w_map_pts,
                              const OnlineTrackerOptions& opts) {
  opts_ = opts;

  // Push our own (smaller) tracking window into the MatchOptions copy that
  // the matcher will see.  MatchFullSubmap ignores these (it uses 1e6·res
  // and π); only Match() reads them.
  opts_.match.linear_search_window  = opts_.linear_search_window;
  opts_.match.angular_search_window = opts_.angular_search_window;

  const std::vector<Point2f> map_f = ToFloatPoints(w_map_pts);

  // B&B grid (matching).
  grid_ = std::make_unique<OccupancyGrid>(
      OccupancyGrid::FromPoints(map_f, opts_.match.resolution));
  grid_->GaussianBlur(opts_.match.gaussian_sigma_cells);

  matcher_ = std::make_unique<FastCorrelativeScanMatcher2D>(*grid_, opts_.match);

  // Refinement grid (smoother, only if Ceres enabled).
  if (opts_.ceres_refine.enabled) {
    refine_grid_ = std::make_unique<OccupancyGrid>(
        OccupancyGrid::FromPoints(map_f, opts_.match.resolution));
    refine_grid_->GaussianBlur(opts_.ceres_refine.refine_blur_sigma_cells);
  }

  spdlog::info("OnlineLocalTracker init: grid {}x{}, linear_window=±{:.2f} m, "
               "angular_window=±{:.2f} rad, ceres_refine={}",
               grid_->cell_limits().num_x_cells,
               grid_->cell_limits().num_y_cells,
               opts_.linear_search_window,
               opts_.angular_search_window,
               opts_.ceres_refine.enabled);
}

void OnlineLocalTracker::SetInitialPose(const Eigen::Isometry2d& w_T_b) {
  w_T_b_ = w_T_b;
  has_initial_pose_ = true;
}

Eigen::Isometry2d OnlineLocalTracker::RefineIfEnabled(
    const std::vector<Point2f>& scan,
    const Eigen::Isometry2d& init_pose,
    float* inlier_ratio) {
  if (!opts_.ceres_refine.enabled) {
    *inlier_ratio = 1.f;
    return init_pose;
  }

#ifdef FAST_CSM_USE_CERES
  // Inlier filter against the refinement grid.
  std::vector<Point2f> scan_for_lm;
  scan_for_lm.reserve(scan.size());
  const float thresh = opts_.ceres_refine.inlier_threshold;
  if (thresh > 0.f) {
    const Eigen::Matrix2d R = init_pose.linear();
    const Eigen::Vector2d t = init_pose.translation();
    for (const auto& bp : scan) {
      const Eigen::Vector2d wp = R * bp.cast<double>() + t;
      const Eigen::Array2i idx =
          refine_grid_->limits().GetCellIndex(wp.cast<float>());
      if (refine_grid_->GetProbability(idx) >= thresh) {
        scan_for_lm.push_back(bp);
      }
    }
  } else {
    scan_for_lm = scan;
  }
  *inlier_ratio = scan.empty() ? 0.f :
      static_cast<float>(scan_for_lm.size()) /
      static_cast<float>(scan.size());

  if (scan_for_lm.empty()) return init_pose;

  Eigen::Isometry2d refined;
  if (RefinePoseCeres(*refine_grid_, scan_for_lm, init_pose,
                      opts_.ceres_refine, &refined)) {
    return refined;
  }
  return init_pose;
#else
  static bool warned = false;
  if (!warned) {
    warned = true;
    spdlog::warn("OnlineLocalTracker: ceres_refine.enabled but library built "
                 "without FAST_CSM_USE_CERES; refinement will be skipped");
  }
  *inlier_ratio = 1.f;
  return init_pose;
#endif
}

TrackResult OnlineLocalTracker::TrackWithYawDelta(
    const std::vector<Eigen::Vector2d>& b_scan,
    double bm1_yaw_delta_rad) {
  Eigen::Isometry2d bm1_T_b = Eigen::Isometry2d::Identity();
  bm1_T_b.linear() = Eigen::Rotation2Dd(bm1_yaw_delta_rad).toRotationMatrix();
  // translation stays zero — see header docstring for rationale.
  return Track(b_scan, bm1_T_b);
}

TrackResult OnlineLocalTracker::Track(
    const std::vector<Eigen::Vector2d>& b_scan,
    const Eigen::Isometry2d& bm1_T_b) {
  TrackResult r;
  if (!matcher_) {
    spdlog::error("OnlineLocalTracker::Track called before Init()");
    return r;
  }

  spdlog::stopwatch sw;
  const std::vector<Point2f> scan_f = ToFloatPoints(b_scan);

  Eigen::Isometry2d est;
  float score = 0.f;
  bool ok = false;

  if (!has_initial_pose_) {
    // First frame: global search to bootstrap.
    spdlog::info("First Track() call: running MatchFullSubmap "
                 "(no prior pose).");
    ok = matcher_->MatchFullSubmap(scan_f, &score, &est);
    r.used_global_search = true;
  } else {
    // Compose prior from last pose + IMU/odom delta.
    const Eigen::Isometry2d prior = w_T_b_ * bm1_T_b;
    ok = matcher_->Match(prior, scan_f, &score, &est);

    if (!ok && opts_.relocalize_on_failure) {
      spdlog::warn("Local match failed (score ≤ min_score = {:.2f}); "
                   "falling back to MatchFullSubmap.",
                   opts_.match.min_score);
      ok = matcher_->MatchFullSubmap(scan_f, &score, &est);
      r.used_global_search = true;
    }
  }

  if (!ok) {
    r.process_time_s = sw.elapsed().count();
    return r;
  }

  // Optional sub-cell refinement.
  est = RefineIfEnabled(scan_f, est, &r.inlier_ratio);

  // Commit state.
  w_T_b_ = est;
  has_initial_pose_ = true;

  r.ok = true;
  r.w_T_b = est;
  r.score = score;
  r.process_time_s = sw.elapsed().count();
  return r;
}

}  // namespace fast_csm
