#ifndef FAST_CSM_ONLINE_TRACKER_H_
#define FAST_CSM_ONLINE_TRACKER_H_

#include <memory>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "fast_csm/occupancy_grid.h"
#include "fast_csm/scan_matcher.h"
#include "fast_csm/types.h"

namespace fast_csm {

// Configuration for OnlineLocalTracker.  All fields are independent of
// MatchOptions's ones — `linear_search_window` and `angular_search_window`
// here are the *tracking* (small) window, not the global one.
struct OnlineTrackerOptions {
  MatchOptions match;                // grid resolution, blur, B&B depth, etc.
  CeresRefineOptions ceres_refine;   // optional sub-cell refinement

  // Per-frame search window around the prior pose (composed from the last
  // estimate and the caller-supplied IMU/odometry delta).  Smaller = faster
  // but less tolerant of bad priors.  Defaults sized for a typical 100 Hz
  // LiDAR with reasonable IMU/odometry — at most ~25 cm and ~17° per frame.
  double linear_search_window  = 0.25;   // meters, ±
  double angular_search_window = 0.30;   // radians, ±

  // If a windowed match fails (score ≤ min_score), automatically fall back
  // to MatchFullSubmap for re-localization.  Slower for that single frame
  // but recovers from "lost lock" without caller intervention.
  bool relocalize_on_failure = true;
};

struct TrackResult {
  bool   ok = false;
  Eigen::Isometry2d w_T_b = Eigen::Isometry2d::Identity();
  float  score = 0.f;
  float  inlier_ratio = 1.f;       // 1.0 if Ceres / inlier filter not used
  double process_time_s = 0.0;
  // True if this Track() call ran MatchFullSubmap (first frame, or
  // post-failure relocalization).  Useful for logging / diagnostics.
  bool   used_global_search = false;
};

// Online 2D scan-to-map tracker.  Builds the map (occupancy grid +
// precomputation stack + optional refinement grid) once at Init() time,
// then per-frame Track() runs:
//
//   prior = w_T_b · bm1_T_b              // compose IMU/odom delta
//   est   = matcher.Match(prior, scan)    // windowed B&B
//   est   = RefinePoseCeres(est, scan)    // optional sub-cell polish
//
// First Track() call (or any post-failure call when
// `relocalize_on_failure=true`) falls through to MatchFullSubmap so the
// caller does not need to bootstrap the initial pose explicitly — though
// you can also seed it via SetInitialPose() (e.g. from a prior session,
// GPS, or an external GlobalRegistration() result).
//
// Designed for >50 Hz tracking on a typical map; a windowed Match() costs
// ~10× less than a full-submap search.
//
// Tradeoff vs. point-to-plane tracking (e.g. rovislam2d):
//   This tracker matches scans against a *probability grid*, so the cost
//   landscape lacks the per-direction discrimination that point-to-plane
//   normals provide.  On real LiDAR data, a point-to-plane local matcher
//   like rovislam2d will produce tighter per-frame residuals.  Use this
//   class when you don't have rovislam2d available, or when the simpler
//   probability-grid pipeline is sufficient for your accuracy budget.
//   For best results, use fast_csm::GlobalRegistration() for the initial
//   pose and hand off to rovislam2d for tracking — see the docstring on
//   GlobalRegistration() in registration.h.
class OnlineLocalTracker {
 public:
  OnlineLocalTracker();
  ~OnlineLocalTracker();
  OnlineLocalTracker(const OnlineLocalTracker&) = delete;
  OnlineLocalTracker& operator=(const OnlineLocalTracker&) = delete;

  // Build the map.  Call once before any Track().  After this the matcher
  // owns the precomputation stack and per-frame Track() does no allocation
  // beyond the scan downsample buffer.
  void Init(const std::vector<Eigen::Vector2d>& w_map_pts,
            const OnlineTrackerOptions& opts);

  // Optional: seed the initial pose (skip the first-frame global search).
  void SetInitialPose(const Eigen::Isometry2d& w_T_b);

  // Per-frame entry point.  `bm1_T_b` is the relative motion from the
  // previous body pose to the current — typically derived from IMU pre-
  // integration or wheel odometry between scan timestamps.  Identity is
  // a safe default when no odometry is available (smaller effective
  // search radius).
  //
  // Rotation-vs-translation guidance: a typical 6-axis IMU's gyro
  // integrates accurately over short intervals, but its accel-derived
  // translation drifts within milliseconds.  Standard practice (matching
  // rovislam2d's design) is to feed *only the relative yaw* and leave
  // the translation at zero — the matcher then resolves translation from
  // the scan against the map.  See the `TrackWithYawDelta()` overload
  // below for that exact pattern.
  TrackResult Track(const std::vector<Eigen::Vector2d>& b_scan,
                    const Eigen::Isometry2d& bm1_T_b = Eigen::Isometry2d::Identity());

  // Convenience overload: pass only the relative yaw angle (radians) from
  // the IMU gyro between the previous and current scan timestamps.
  // Translation in the prior is left at zero — the matcher resolves it
  // from the scan-to-map alignment.  Equivalent to constructing an
  // Eigen::Isometry2d with rotation = Rotation2D(yaw) and translation = 0,
  // then calling Track(scan, that).
  TrackResult TrackWithYawDelta(const std::vector<Eigen::Vector2d>& b_scan,
                                double bm1_yaw_delta_rad);

  // Current pose (last successful Track() output).
  Eigen::Isometry2d CurrentPose() const { return w_T_b_; }
  bool HasInitialPose() const { return has_initial_pose_; }

 private:
  // Internal helper: run Ceres refinement on `init_pose` against the
  // refinement grid + voxel-downsampled scan.  Returns refined pose; on
  // failure returns init_pose unchanged.  Sets *inlier_ratio.
  Eigen::Isometry2d RefineIfEnabled(const std::vector<Point2f>& scan,
                                    const Eigen::Isometry2d& init_pose,
                                    float* inlier_ratio);

  OnlineTrackerOptions opts_;
  std::unique_ptr<OccupancyGrid> grid_;
  std::unique_ptr<OccupancyGrid> refine_grid_;   // null when Ceres disabled
  std::unique_ptr<FastCorrelativeScanMatcher2D> matcher_;

  Eigen::Isometry2d w_T_b_ = Eigen::Isometry2d::Identity();
  bool has_initial_pose_ = false;
};

}  // namespace fast_csm

#endif  // FAST_CSM_ONLINE_TRACKER_H_
