#ifndef FAST_CSM_REGISTRATION_H_
#define FAST_CSM_REGISTRATION_H_

#include <vector>

#include <Eigen/Core>

#include "fast_csm/types.h"

namespace fast_csm {

// One-shot registration result.
struct RegistrationResult {
  // True iff a match scoring strictly above `options.min_score` was found.
  // When false, `w_T_b` is left at the identity.
  bool ok = false;

  // Matching score in [0, 1].
  float score = 0.f;

  // Wall-clock time of the full registration pipeline (rasterize + blur +
  // precomputation stack + MatchFullSubmap).  Excludes caller-side point
  // loading / conversion.
  double registration_time_s = 0.0;

  // SE(2) embedded in SE(3) as a 4×4 homogeneous matrix, satisfying
  //     w_p = w_T_b · b_p
  // Rotation is about z; z = 0 everywhere.
  Eigen::Matrix4d w_T_b = Eigen::Matrix4d::Identity();

  // Post-Ceres-refinement pose, populated when
  //   options.ceres_refine.enabled == true  AND
  //   the library was built with FAST_CSM_USE_CERES=ON.
  // Otherwise equal to w_T_b (so downstream code can use this field
  // unconditionally).
  Eigen::Matrix4d w_T_b_refined = Eigen::Matrix4d::Identity();

  // Time spent in Ceres refinement only (0 if not enabled).
  double refinement_time_s = 0.0;

  // Fraction of scan points used for refinement (i.e., whose probability at
  // the B&B pose was ≥ `options.ceres_refine.inlier_threshold`).  When
  // refinement is disabled or the threshold is 0, this is 1.0.
  //
  // Independent quality signal beyond `score`: a high score with a low
  // inlier_ratio means the matcher latched onto a small subset of the
  // scan — suspicious, likely a local optimum.
  float inlier_ratio = 1.0f;
};

// Convenience one-call global-registration pipeline: rasterize `w_pts` into
// an occupancy grid, Gaussian-blur it, build the branch-and-bound
// precomputation stack, and MatchFullSubmap `b_pts` against it.  Optionally
// runs a Ceres nonlinear-least-squares refinement pass (see
// CeresRefineOptions in types.h) when the library is built with
// FAST_CSM_USE_CERES=ON.
//
// The returned w_T_b satisfies  w_p = w_T_b · b_p,  i.e. applying it to a
// body-frame point yields its world-frame expression.
//
// `options.resolution` and related fields default to the values in
// MatchOptions (types.h).  For large map-scale clouds, override
// `options.scan_voxel_size` and/or `options.angular_step_size_override` if
// the defaults are too slow.
//
// Recommended use: this function shines as a *bootstrap / global pose
// initializer*.  Branch-and-bound globally searches the map without any
// prior, returning a pose with cell-resolution accuracy + Ceres sub-cell
// polish — perfect for the "robot just powered on, where am I?" problem.
//
// For per-frame online tracking, prefer a point-to-plane local matcher
// (e.g. rovislam2d's RoviSlam2D::ProcessPointcloud2DFiltered) once the
// initial pose is known.  fast_csm's OnlineLocalTracker is also available
// as a Cartographer-style alternative, but probability-grid methods give
// up direction information that point-to-plane normals retain — so
// rovislam2d-style tracking will produce tighter per-frame residuals on
// real LiDAR data.
//
// Recommended integration with rovislam2d:
//
//     // Frame 0: bootstrap pose (no prior needed).
//     auto r = fast_csm::GlobalRegistration(map_pts, first_scan_pts);
//     if (!r.ok || r.score < 0.5) { /* low-confidence; retry */ }
//     const Eigen::Matrix4d& T = r.w_T_b_refined;
//     const double yaw = std::atan2(T(1, 0), T(0, 0));
//     manif::SE2d w_T_b_init(T(0, 3), T(1, 3), yaw);
//
//     // Frames 1+: point-to-plane local tracking.
//     rovi::RoviSlam2D rovi;
//     rovi.Init(rovi_yaml_path);
//     rovi.SetInitialPose(w_T_b_init);
//     for (each scan + IMU yaw delta) {
//       manif::SE2d bm1_T_b(0, 0, yaw_delta);                        // gyro only
//       auto [w_T_b, w_T_b_filtered] =
//           rovi.ProcessPointcloud2DFiltered(scan, bm1_T_b);
//     }
RegistrationResult GlobalRegistration(const std::vector<Eigen::Vector2d>& w_pts,
                            const std::vector<Eigen::Vector2d>& b_pts,
                            const MatchOptions& options = {});

// Overload for column-major 2×N matrices (each column is a point).
RegistrationResult GlobalRegistration(
    const Eigen::Matrix<double, 2, Eigen::Dynamic>& w_pts,
    const Eigen::Matrix<double, 2, Eigen::Dynamic>& b_pts,
    const MatchOptions& options = {});

}  // namespace fast_csm

#endif  // FAST_CSM_REGISTRATION_H_
