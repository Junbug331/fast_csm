#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <open3d/io/PointCloudIO.h>
#include <open3d/geometry/PointCloud.h>

#include <yaml-cpp/yaml.h>

#include "fast_csm/online_tracker.h"

#include "spdlog/spdlog.h"

namespace {

constexpr double kPi = 3.14159265358979323846;
const std::string kProjectDir = FAST_CSM_PROJECT_DIR;

struct ExampleConfig {
  std::string w_map;
  std::vector<std::string> b_scans;
  std::string registered_first_output;
  std::string registered_last_output;
  std::string log_level = "info";
  fast_csm::OnlineTrackerOptions tracker;
};

std::string ResolvePath(const std::string& p) {
  std::filesystem::path path(p);
  return path.is_absolute() ? p : (kProjectDir + "/" + p);
}

ExampleConfig LoadConfig(const std::string& path) {
  const YAML::Node root = YAML::LoadFile(path);
  ExampleConfig cfg;

  if (!root["w_map"] || !root["b_scans"]) {
    throw std::runtime_error("config must contain w_map and b_scans");
  }
  cfg.w_map = ResolvePath(root["w_map"].as<std::string>());
  for (const auto& s : root["b_scans"]) {
    cfg.b_scans.push_back(ResolvePath(s.as<std::string>()));
  }
  if (root["registered_first_output"]) {
    cfg.registered_first_output =
        ResolvePath(root["registered_first_output"].as<std::string>());
  }
  if (root["registered_last_output"]) {
    cfg.registered_last_output =
        ResolvePath(root["registered_last_output"].as<std::string>());
  }
  if (root["log_level"]) cfg.log_level = root["log_level"].as<std::string>();

  if (const auto m = root["match"]) {
    auto& o = cfg.tracker.match;
    if (m["resolution"])                 o.resolution = m["resolution"].as<double>();
    if (m["branch_and_bound_depth"])     o.branch_and_bound_depth = m["branch_and_bound_depth"].as<int>();
    if (m["min_score"])                  o.min_score = m["min_score"].as<float>();
    if (m["gaussian_sigma_cells"])       o.gaussian_sigma_cells = m["gaussian_sigma_cells"].as<float>();
    if (m["scan_voxel_size"])            o.scan_voxel_size = m["scan_voxel_size"].as<double>();
    if (m["angular_step_size_override"]) o.angular_step_size_override = m["angular_step_size_override"].as<double>();
    if (m["max_range"])                  o.max_range = m["max_range"].as<double>();
  }
  if (const auto t = root["tracking"]) {
    if (t["linear_search_window"])  cfg.tracker.linear_search_window = t["linear_search_window"].as<double>();
    if (t["angular_search_window"]) cfg.tracker.angular_search_window = t["angular_search_window"].as<double>();
    if (t["relocalize_on_failure"]) cfg.tracker.relocalize_on_failure = t["relocalize_on_failure"].as<bool>();
  }
  if (const auto r = root["ceres_refine"]) {
    auto& c = cfg.tracker.ceres_refine;
    if (r["enabled"])                 c.enabled = r["enabled"].as<bool>();
    if (r["max_iterations"])          c.max_iterations = r["max_iterations"].as<int>();
    if (r["occupied_space_weight"])   c.occupied_space_weight = r["occupied_space_weight"].as<double>();
    if (r["refine_blur_sigma_cells"]) c.refine_blur_sigma_cells = r["refine_blur_sigma_cells"].as<float>();
    if (r["huber_delta"])             c.huber_delta = r["huber_delta"].as<double>();
    if (r["inlier_threshold"])        c.inlier_threshold = r["inlier_threshold"].as<float>();
  }
  return cfg;
}

void SetLogLevel(const std::string& level) {
  if (level == "trace")      spdlog::set_level(spdlog::level::trace);
  else if (level == "debug") spdlog::set_level(spdlog::level::debug);
  else if (level == "info")  spdlog::set_level(spdlog::level::info);
  else if (level == "warn")  spdlog::set_level(spdlog::level::warn);
  else if (level == "error") spdlog::set_level(spdlog::level::err);
  else throw std::runtime_error("unknown log level: " + level);
}

std::shared_ptr<open3d::geometry::PointCloud> LoadPcd(const std::string& path) {
  auto cloud = open3d::io::CreatePointCloudFromFile(path);
  if (!cloud || cloud->IsEmpty()) {
    throw std::runtime_error("failed to load PCD: " + path);
  }
  return cloud;
}

std::vector<Eigen::Vector2d> ExtractXY(
    const open3d::geometry::PointCloud& cloud) {
  std::vector<Eigen::Vector2d> out;
  out.reserve(cloud.points_.size());
  for (const auto& p : cloud.points_) out.emplace_back(p.x(), p.y());
  return out;
}

// Apply w_T_b to every point in `b_cloud` (z preserved) and write as PCD.
void WriteRegisteredPcd(const std::string& path,
                        const open3d::geometry::PointCloud& b_cloud,
                        const Eigen::Isometry2d& w_T_b_2d) {
  if (path.empty()) return;
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);

  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T.block<2, 2>(0, 0) = w_T_b_2d.linear();
  T.block<2, 1>(0, 3) = w_T_b_2d.translation();
  Eigen::Affine3d aff(T);

  open3d::geometry::PointCloud registered = b_cloud;
  for (auto& p : registered.points_) p = aff * p;
  open3d::io::WritePointCloud(path, registered);
}

void PrintFrame(int idx, const fast_csm::TrackResult& r) {
  const double tx = r.w_T_b.translation().x();
  const double ty = r.w_T_b.translation().y();
  const double yaw_deg =
      std::atan2(r.w_T_b.linear()(1, 0), r.w_T_b.linear()(0, 0)) * 180.0 / kPi;

  std::cout << std::fixed
            << "frame " << std::setw(2) << idx << "  "
            << (r.used_global_search ? "[GLOBAL]" : "[ local]") << "  "
            << "score=" << std::setprecision(3) << r.score << "  "
            << "t=("  << std::setprecision(3) << tx << ", " << ty << ") m  "
            << "yaw=" << std::setprecision(3) << yaw_deg << " deg  "
            << "inlier=" << std::setprecision(3) << r.inlier_ratio << "  "
            << "time=" << std::setprecision(2) << r.process_time_s * 1000.0
            << " ms\n";
}

}  // namespace

int main() {
  spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");

  const std::string config_path =
      kProjectDir + "/example/online_tracker_config.yaml";

  ExampleConfig cfg;
  try {
    spdlog::info("Loading config: {}", config_path);
    cfg = LoadConfig(config_path);
    SetLogLevel(cfg.log_level);
  } catch (const std::exception& e) {
    spdlog::error("Config load failed: {}", e.what());
    return 1;
  }

  try {
    spdlog::info("Loading w_map from {}", cfg.w_map);
    const auto w_cloud = LoadPcd(cfg.w_map);
    const auto w_points = ExtractXY(*w_cloud);
    spdlog::info("  {} points", w_points.size());

    fast_csm::OnlineLocalTracker tracker;
    tracker.Init(w_points, cfg.tracker);

    std::cout << "\n=== OnlineLocalTracker run ("
              << cfg.b_scans.size() << " frames) ===\n";

    std::shared_ptr<open3d::geometry::PointCloud> last_b_cloud;
    fast_csm::TrackResult first_result, last_result;

    for (size_t i = 0; i < cfg.b_scans.size(); ++i) {
      const auto b_cloud = LoadPcd(cfg.b_scans[i]);
      const auto b_points = ExtractXY(*b_cloud);

      // No real IMU/odometry here — pass identity.  In a real loop you'd
      // pre-integrate IMU between scan timestamps, or use wheel-encoder
      // odometry, and pass that as bm1_T_b.
      const auto r = tracker.Track(b_points, Eigen::Isometry2d::Identity());

      if (!r.ok) {
        spdlog::error("frame {} match failed", i);
        continue;
      }
      PrintFrame(static_cast<int>(i), r);

      if (i == 0) {
        first_result = r;
        WriteRegisteredPcd(cfg.registered_first_output, *b_cloud, r.w_T_b);
      }
      last_result = r;
      last_b_cloud = b_cloud;
    }

    if (last_b_cloud) {
      WriteRegisteredPcd(cfg.registered_last_output, *last_b_cloud,
                         last_result.w_T_b);
    }

    std::cout << "\n=== Summary ===\n";
    std::cout << "First-frame (global) time: "
              << std::fixed << std::setprecision(2)
              << first_result.process_time_s * 1000.0 << " ms\n";
    std::cout << "Last-frame  (local)  time: "
              << last_result.process_time_s * 1000.0 << " ms\n";
    std::cout << "Speedup:                   "
              << std::setprecision(1)
              << (first_result.process_time_s / last_result.process_time_s)
              << "x\n";

    return 0;
  } catch (const std::exception& e) {
    spdlog::error("Fatal: {}", e.what());
    return 1;
  }
}
