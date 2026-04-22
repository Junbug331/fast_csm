#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <open3d/io/PointCloudIO.h>
#include <open3d/geometry/PointCloud.h>

#include <yaml-cpp/yaml.h>

#include "fast_csm/occupancy_grid.h"
#include "fast_csm/scan_matcher.h"
#include "fast_csm/types.h"

#include "spdlog/spdlog.h"

namespace {

using fast_csm::Point2f;

constexpr double kPi = 3.14159265358979323846;
const std::string kProjectDir = FAST_CSM_PROJECT_DIR;

struct TestConfig {
  std::string w_map_path;
  std::string b_map_path;
  std::string ground_truth_path;
  fast_csm::MatchOptions options;
};

std::string ResolvePath(const std::string& p) {
  std::filesystem::path path(p);
  return path.is_absolute() ? p : (kProjectDir + "/" + p);
}

TestConfig LoadTestConfig(const std::string& path) {
  const YAML::Node root = YAML::LoadFile(path);
  TestConfig cfg;

  if (!root["w_map"] || !root["b_map"] || !root["ground_truth"]) {
    throw std::runtime_error(
        "config " + path + " must contain w_map, b_map, ground_truth");
  }
  cfg.w_map_path        = ResolvePath(root["w_map"].as<std::string>());
  cfg.b_map_path        = ResolvePath(root["b_map"].as<std::string>());
  cfg.ground_truth_path = ResolvePath(root["ground_truth"].as<std::string>());

  if (const auto m = root["match"]) {
    auto& o = cfg.options;
    if (m["resolution"])                 o.resolution = m["resolution"].as<double>();
    if (m["branch_and_bound_depth"])     o.branch_and_bound_depth = m["branch_and_bound_depth"].as<int>();
    if (m["min_score"])                  o.min_score = m["min_score"].as<float>();
    if (m["gaussian_sigma_cells"])       o.gaussian_sigma_cells = m["gaussian_sigma_cells"].as<float>();
    if (m["scan_voxel_size"])            o.scan_voxel_size = m["scan_voxel_size"].as<double>();
    if (m["angular_step_size_override"]) o.angular_step_size_override = m["angular_step_size_override"].as<double>();
    if (m["max_range"])                  o.max_range = m["max_range"].as<double>();
  }
  if (const auto r = root["ceres_refine"]) {
    auto& c = cfg.options.ceres_refine;
    if (r["enabled"])                 c.enabled = r["enabled"].as<bool>();
    if (r["max_iterations"])          c.max_iterations = r["max_iterations"].as<int>();
    if (r["occupied_space_weight"])   c.occupied_space_weight = r["occupied_space_weight"].as<double>();
    if (r["refine_blur_sigma_cells"]) c.refine_blur_sigma_cells = r["refine_blur_sigma_cells"].as<float>();
    if (r["huber_delta"])             c.huber_delta = r["huber_delta"].as<double>();
    if (r["inlier_threshold"])        c.inlier_threshold = r["inlier_threshold"].as<float>();
  }
  return cfg;
}

std::vector<Point2f> LoadPcdXY(const std::string& path) {
  auto cloud = open3d::io::CreatePointCloudFromFile(path);
  if (!cloud || cloud->IsEmpty()) {
    throw std::runtime_error("failed to load PCD: " + path);
  }
  std::vector<Point2f> out;
  out.reserve(cloud->points_.size());
  for (const auto& p : cloud->points_) {
    out.emplace_back(static_cast<float>(p.x()), static_cast<float>(p.y()));
  }
  return out;
}

Eigen::Isometry2d MakeTransform(double tx, double ty, double theta) {
  Eigen::Isometry2d T = Eigen::Isometry2d::Identity();
  T.linear() = Eigen::Rotation2Dd(theta).toRotationMatrix();
  T.translation() = Eigen::Vector2d(tx, ty);
  return T;
}

std::vector<Point2f> TransformPoints(const std::vector<Point2f>& pts,
                                     const Eigen::Isometry2d& T) {
  std::vector<Point2f> out;
  out.reserve(pts.size());
  const Eigen::Matrix2d R = T.linear();
  const Eigen::Vector2d t = T.translation();
  for (const auto& p : pts) {
    const Eigen::Vector2d q = R * p.cast<double>() + t;
    out.emplace_back(static_cast<float>(q.x()), static_cast<float>(q.y()));
  }
  return out;
}

double WrapPi(double a) {
  while (a >  kPi) a -= 2 * kPi;
  while (a < -kPi) a += 2 * kPi;
  return a;
}

double RotAngle(const Eigen::Isometry2d& T) {
  return std::atan2(T.linear()(1, 0), T.linear()(0, 0));
}

struct MatchResult {
  bool ok;
  float score;
  Eigen::Isometry2d w_T_b;
  double match_time_s;
};

MatchResult RunMatch(const std::vector<Point2f>& w_source,
                     const std::vector<Point2f>& b_scan,
                     const fast_csm::MatchOptions& opts) {
  auto grid = fast_csm::OccupancyGrid::FromPoints(w_source, opts.resolution);
  grid.GaussianBlur(opts.gaussian_sigma_cells);
  fast_csm::FastCorrelativeScanMatcher2D matcher(grid, opts);

  MatchResult r{false, 0.f, Eigen::Isometry2d::Identity(), 0.0};
  const auto t0 = std::chrono::steady_clock::now();
  r.ok = matcher.MatchFullSubmap(b_scan, &r.score, &r.w_T_b);
  const auto t1 = std::chrono::steady_clock::now();
  r.match_time_s = std::chrono::duration<double>(t1 - t0).count();
  return r;
}

struct TestOutcome {
  std::string name;
  bool passed = true;
  float score = 0.f;
  double t_err_m = 0.0;
  double r_err_deg = 0.0;
  double match_time_s = 0.0;
  std::string note;
};

void AppendNote(TestOutcome& o, const std::string& msg) {
  if (!o.note.empty()) o.note += "; ";
  o.note += msg;
}

TestOutcome RunRecoveryTest(
    const std::string& name, const std::vector<Point2f>& w_source,
    const Eigen::Isometry2d& T_gt,
    const std::function<std::vector<Point2f>(const std::vector<Point2f>&)>& synth,
    const fast_csm::MatchOptions& opts,
    double t_tol, double r_tol_deg) {
  TestOutcome o;
  o.name = name;
  const auto b_scan = synth(w_source);
  spdlog::info("[{}] b_scan: {} points", name, b_scan.size());

  const MatchResult r = RunMatch(w_source, b_scan, opts);
  o.score = r.score;
  o.match_time_s = r.match_time_s;

  if (!r.ok) {
    o.passed = false;
    AppendNote(o, "score <= min_score");
    return o;
  }

  const Eigen::Isometry2d expected = T_gt.inverse();
  const Eigen::Vector2d te = r.w_T_b.translation() - expected.translation();
  o.t_err_m = te.norm();
  o.r_err_deg = std::fabs(WrapPi(RotAngle(r.w_T_b) - RotAngle(expected)))
                * 180.0 / kPi;

  if (o.t_err_m > t_tol) {
    o.passed = false;
    AppendNote(o, "t_err " + std::to_string(o.t_err_m) + " > " +
                      std::to_string(t_tol));
  }
  if (o.r_err_deg > r_tol_deg) {
    o.passed = false;
    AppendNote(o, "r_err " + std::to_string(o.r_err_deg) + " > " +
                      std::to_string(r_tol_deg));
  }
  return o;
}

Eigen::Isometry2d LoadGtYaml(const std::string& path) {
  YAML::Node root = YAML::LoadFile(path);
  if (!root["w_T_b"]) {
    throw std::runtime_error("missing 'w_T_b' key in " + path);
  }
  const auto seq = root["w_T_b"];
  if (seq.size() != 16) {
    throw std::runtime_error("'w_T_b' must have 16 entries");
  }
  Eigen::Matrix4d T;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      T(r, c) = seq[r * 4 + c].as<double>();
  Eigen::Isometry2d T2 = Eigen::Isometry2d::Identity();
  T2.linear() = T.block<2, 2>(0, 0);
  T2.translation() = T.block<2, 1>(0, 3);
  return T2;
}

TestOutcome RunRealDataTest(const std::vector<Point2f>& w_map,
                            const std::vector<Point2f>& b_map,
                            const Eigen::Isometry2d& gt,
                            const fast_csm::MatchOptions& opts,
                            double t_tol, double r_tol_deg) {
  TestOutcome o;
  o.name = "T7 real_data";

  const MatchResult r = RunMatch(w_map, b_map, opts);
  o.score = r.score;
  o.match_time_s = r.match_time_s;

  if (!r.ok) {
    o.passed = false;
    AppendNote(o, "score <= min_score");
    return o;
  }

  const Eigen::Vector2d te = r.w_T_b.translation() - gt.translation();
  o.t_err_m = te.norm();
  o.r_err_deg = std::fabs(WrapPi(RotAngle(r.w_T_b) - RotAngle(gt)))
                * 180.0 / kPi;

  if (o.t_err_m > t_tol) {
    o.passed = false;
    AppendNote(o, "t_err " + std::to_string(o.t_err_m) + " > " +
                      std::to_string(t_tol));
  }
  if (o.r_err_deg > r_tol_deg) {
    o.passed = false;
    AppendNote(o, "r_err " + std::to_string(o.r_err_deg) + " > " +
                      std::to_string(r_tol_deg));
  }
  return o;
}

}  // namespace

int main() {
  spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
  spdlog::set_level(spdlog::level::info);

  const std::string config_path = kProjectDir + "/config/test_config.yaml";

  TestConfig cfg;
  try {
    spdlog::info("Loading config: {}", config_path);
    cfg = LoadTestConfig(config_path);
  } catch (const std::exception& e) {
    spdlog::error("Config load failed: {}", e.what());
    return 1;
  }

  spdlog::info("Loading source map from {}", cfg.w_map_path);
  std::vector<Point2f> w_source;
  try {
    w_source = LoadPcdXY(cfg.w_map_path);
  } catch (const std::exception& e) {
    spdlog::error("Failed: {}", e.what());
    return 1;
  }
  spdlog::info("  {} points", w_source.size());

  // Compute max range (from origin) for tolerance reasoning.
  double max_range = 0.0;
  for (const auto& p : w_source) {
    const double r = std::hypot(static_cast<double>(p.x()),
                                static_cast<double>(p.y()));
    if (r > max_range) max_range = r;
  }
  const double kRes = cfg.options.resolution;
  const double ang_step = std::acos(
      1.0 - (kRes * kRes) / (2.0 * max_range * max_range));
  spdlog::info("max_range = {:.2f} m, angular_step = {:.4f} rad ({:.3f} deg)",
               max_range, ang_step, ang_step * 180.0 / kPi);

  const double rdeg1 = ang_step * 180.0 / kPi;
  const double rdeg2 = 2 * rdeg1;
  const double rdeg4 = 3 * rdeg1;

  std::vector<TestOutcome> outs;

  // T1 identity.
  outs.push_back(RunRecoveryTest(
      "T1 identity", w_source, Eigen::Isometry2d::Identity(),
      [](const auto& pts) { return pts; },
      cfg.options, kRes, rdeg1));

  // T2 translation(2, 3).
  {
    const auto T_gt = MakeTransform(2.0, 3.0, 0.0);
    outs.push_back(RunRecoveryTest(
        "T2 translate(2,3)", w_source, T_gt,
        [&](const auto& pts) { return TransformPoints(pts, T_gt); },
        cfg.options, 2 * kRes, rdeg1));
  }

  // T3 rotation(45°).
  {
    const auto T_gt = MakeTransform(0.0, 0.0, kPi / 4);
    outs.push_back(RunRecoveryTest(
        "T3 rot(45deg)", w_source, T_gt,
        [&](const auto& pts) { return TransformPoints(pts, T_gt); },
        cfg.options, kRes, rdeg2));
  }

  // T4 full SE(2).
  {
    const auto T_gt = MakeTransform(5.0, -3.0, kPi / 6);  // 30°
    outs.push_back(RunRecoveryTest(
        "T4 SE(2) translate(5,-3) rot(30deg)", w_source, T_gt,
        [&](const auto& pts) { return TransformPoints(pts, T_gt); },
        cfg.options, 3 * kRes, rdeg4));
  }

  // T5 partial overlap via a 120° FOV cone about the centroid.
  {
    const auto T_gt = MakeTransform(5.0, -3.0, kPi / 6);
    outs.push_back(RunRecoveryTest(
        "T5 partial_overlap", w_source, T_gt,
        [&](const std::vector<Point2f>& pts) {
          Eigen::Vector2d c = Eigen::Vector2d::Zero();
          for (const auto& p : pts) c += p.cast<double>();
          c /= static_cast<double>(pts.size());
          const double half_fov_rad = kPi * 60.0 / 180.0;  // 120° full
          std::vector<Point2f> kept;
          kept.reserve(pts.size() / 2);
          for (const auto& p : pts) {
            const Eigen::Vector2d v = p.cast<double>() - c;
            if (std::fabs(std::atan2(v.y(), v.x())) <= half_fov_rad) {
              kept.push_back(p);
            }
          }
          return TransformPoints(kept, T_gt);
        },
        cfg.options, 3 * kRes, rdeg4));
  }

  // T6 Gaussian noise σ = 0.02 m.
  {
    const auto T_gt = MakeTransform(5.0, -3.0, kPi / 6);
    std::mt19937 rng(42);
    std::normal_distribution<float> noise(0.0f, 0.02f);
    outs.push_back(RunRecoveryTest(
        "T6 noise(sigma=0.02)", w_source, T_gt,
        [&](const auto& pts) {
          auto b = TransformPoints(pts, T_gt);
          for (auto& p : b) {
            p.x() += noise(rng);
            p.y() += noise(rng);
          }
          return b;
        },
        cfg.options, 5 * kRes, rdeg4));
  }

  // T7 real data with ground truth.
  try {
    spdlog::info("Loading ground truth from {}", cfg.ground_truth_path);
    const auto gt = LoadGtYaml(cfg.ground_truth_path);
    spdlog::info("Loading b_map from {}", cfg.b_map_path);
    const auto b_map = LoadPcdXY(cfg.b_map_path);
    outs.push_back(RunRealDataTest(
        w_source, b_map, gt, cfg.options, 3 * kRes, rdeg4));
  } catch (const std::exception& e) {
    TestOutcome o;
    o.name = "T7 real_data";
    o.passed = false;
    o.note = e.what();
    outs.push_back(o);
  }

  // Summary.
  std::cout << "\n=== Test Summary ===\n";
  int fails = 0;
  for (const auto& o : outs) {
    std::cout << (o.passed ? "PASS" : "FAIL") << "  "
              << std::left << std::setw(40) << o.name
              << " score=" << std::fixed << std::setprecision(3) << o.score
              << "  t_err=" << std::setprecision(3) << o.t_err_m << " m"
              << "  r_err=" << std::setprecision(3) << o.r_err_deg << " deg"
              << "  time=" << std::setprecision(2) << o.match_time_s << " s";
    if (!o.note.empty()) std::cout << "  [" << o.note << "]";
    std::cout << "\n";
    if (!o.passed) ++fails;
  }
  std::cout << "\n" << (outs.size() - fails) << "/" << outs.size()
            << " tests passed\n";
  return fails == 0 ? 0 : 1;
}
