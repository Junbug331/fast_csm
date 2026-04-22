#include "fast_csm/registration.h"

#include <Eigen/Geometry>

#include "fast_csm/occupancy_grid.h"
#include "fast_csm/scan_matcher.h"

#include "spdlog/spdlog.h"
#include "spdlog/stopwatch.h"

#ifdef FAST_CSM_USE_CERES
#include <cmath>
#include <cstdint>
#include <unordered_set>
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

std::vector<Point2f> ToFloatPoints(
    const Eigen::Matrix<double, 2, Eigen::Dynamic>& m) {
  std::vector<Point2f> out;
  out.reserve(static_cast<size_t>(m.cols()));
  for (Eigen::Index i = 0; i < m.cols(); ++i) {
    out.emplace_back(static_cast<float>(m(0, i)),
                     static_cast<float>(m(1, i)));
  }
  return out;
}

RegistrationResult RegisterImpl(const std::vector<Point2f>& w_pts,
                                const std::vector<Point2f>& b_pts,
                                const MatchOptions& options) {
  RegistrationResult r;

  spdlog::stopwatch sw;

  auto grid = OccupancyGrid::FromPoints(w_pts, options.resolution);
  grid.GaussianBlur(options.gaussian_sigma_cells);
  FastCorrelativeScanMatcher2D matcher(grid, options);

  Eigen::Isometry2d w_T_b_2d;
  r.ok = matcher.MatchFullSubmap(b_pts, &r.score, &w_T_b_2d);

  r.registration_time_s = sw.elapsed().count();
  spdlog::info("GlobalRegistration: pipeline took {:.3}s (ok={}, score={:.3f})",
               sw, r.ok, r.score);

  if (r.ok) {
    r.w_T_b.block<2, 2>(0, 0) = w_T_b_2d.linear();
    r.w_T_b.block<2, 1>(0, 3) = w_T_b_2d.translation();
  }
  // Default refined = unrefined so downstream code can use the refined
  // field unconditionally.
  r.w_T_b_refined = r.w_T_b;

  if (r.ok && options.ceres_refine.enabled) {
#ifdef FAST_CSM_USE_CERES
    spdlog::stopwatch sw_ref;

    // Build a separately-blurred grid for refinement.  The B&B grid uses
    // a smaller sigma so that B&B max-pool upper bounds are tight; LM
    // needs a wider, smoother field or it traps on cell-center peaks.
    auto refine_grid = OccupancyGrid::FromPoints(w_pts, options.resolution);
    refine_grid.GaussianBlur(options.ceres_refine.refine_blur_sigma_cells);

    // Voxel-downsample the scan to match what the B&B matcher saw.
    const double voxel = options.scan_voxel_size > 0.0
                             ? options.scan_voxel_size
                             : 4.0 * options.resolution;
    std::vector<Point2f> scan_for_refine;
    {
      scan_for_refine.reserve(b_pts.size());
      std::unordered_set<uint64_t> seen;
      seen.reserve(b_pts.size());
      const double inv = 1.0 / voxel;
      for (const auto& p : b_pts) {
        const int64_t ix =
            static_cast<int64_t>(std::floor(p.x() * inv));
        const int64_t iy =
            static_cast<int64_t>(std::floor(p.y() * inv));
        const uint64_t ux = static_cast<uint64_t>(ix + (1LL << 31));
        const uint64_t uy = static_cast<uint64_t>(iy + (1LL << 31));
        const uint64_t key = (ux << 32) | (uy & 0xFFFFFFFFULL);
        if (seen.insert(key).second) scan_for_refine.push_back(p);
      }
    }
    // Inlier filter: transform each scan point by the B&B pose, drop those
    // whose blurred-grid probability is below the threshold.  This keeps
    // outlier scan returns (dynamic obstacles, LiDAR noise, out-of-map
    // points) out of the LM cost.
    std::vector<Point2f> scan_for_lm;
    scan_for_lm.reserve(b_pts.size());
    const float inlier_thresh = options.ceres_refine.inlier_threshold;
    if (inlier_thresh > 0.0f) {
      const Eigen::Matrix2d R = w_T_b_2d.linear();
      const Eigen::Vector2d t = w_T_b_2d.translation();
      for (const auto& bp : b_pts) {
        const Eigen::Vector2d wp = R * bp.cast<double>() + t;
        const Eigen::Array2i idx =
            refine_grid.limits().GetCellIndex(wp.cast<float>());
        if (refine_grid.GetProbability(idx) >= inlier_thresh) {
          scan_for_lm.push_back(bp);
        }
      }
    } else {
      scan_for_lm = b_pts;
    }
    r.inlier_ratio = b_pts.empty() ? 0.f :
        static_cast<float>(scan_for_lm.size()) /
        static_cast<float>(b_pts.size());

    spdlog::info("Ceres refinement: using {}/{} scan points "
                 "(voxel={:.3f} m, blur_sigma={:.2f} cells, "
                 "inlier_thresh={:.2f}, huber_delta={:.2f})",
                 scan_for_lm.size(), b_pts.size(), voxel,
                 options.ceres_refine.refine_blur_sigma_cells,
                 options.ceres_refine.inlier_threshold,
                 options.ceres_refine.huber_delta);

    Eigen::Isometry2d refined_2d;
    (void)scan_for_refine;
    if (!scan_for_lm.empty() &&
        RefinePoseCeres(refine_grid, scan_for_lm, w_T_b_2d,
                        options.ceres_refine, &refined_2d)) {
      r.w_T_b_refined = Eigen::Matrix4d::Identity();
      r.w_T_b_refined.block<2, 2>(0, 0) = refined_2d.linear();
      r.w_T_b_refined.block<2, 1>(0, 3) = refined_2d.translation();
      spdlog::info("Ceres refinement: {:.3}s", sw_ref);
    } else {
      spdlog::warn("Ceres refinement did not produce a usable solution; "
                   "returning B&B pose.");
    }
    r.refinement_time_s = sw_ref.elapsed().count();
#else
    spdlog::warn("Ceres refinement requested but library built without "
                 "FAST_CSM_USE_CERES; returning B&B pose.");
#endif
  }
  return r;
}

}  // namespace

RegistrationResult GlobalRegistration(const std::vector<Eigen::Vector2d>& w_pts,
                            const std::vector<Eigen::Vector2d>& b_pts,
                            const MatchOptions& options) {
  return RegisterImpl(ToFloatPoints(w_pts), ToFloatPoints(b_pts), options);
}

RegistrationResult GlobalRegistration(
    const Eigen::Matrix<double, 2, Eigen::Dynamic>& w_pts,
    const Eigen::Matrix<double, 2, Eigen::Dynamic>& b_pts,
    const MatchOptions& options) {
  return RegisterImpl(ToFloatPoints(w_pts), ToFloatPoints(b_pts), options);
}

}  // namespace fast_csm
