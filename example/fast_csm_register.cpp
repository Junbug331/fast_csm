// One-shot global registration example.
//
//   1. Load map (w_map.pcd) and scan (b_map.pcd) via Open3D PCD I/O.
//   2. fast_csm::GlobalRegistration: B&B + (optional) Ceres refinement.
//   3. (Optional) Open3D ICP polish for sub-cm precision on top.
//   4. Write w_T_b YAML and the registered scan PCD for visualization.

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
#include <open3d/pipelines/registration/Registration.h>
#include <open3d/pipelines/registration/TransformationEstimation.h>

#include <yaml-cpp/yaml.h>

#include "fast_csm/registration.h"

#include "spdlog/spdlog.h"
#include "spdlog/stopwatch.h"

namespace {

constexpr double kPi = 3.14159265358979323846;
const std::string kProjectDir = FAST_CSM_PROJECT_DIR;

struct IcpOptions {
  bool   enabled = false;
  int    max_iterations = 50;
  double max_correspondence_distance = 0.5;
  double relative_fitness = 1e-6;
  double relative_rmse = 1e-6;
};

struct ExampleConfig {
  std::string w_map;
  std::string b_map;
  std::string output;
  std::string registered_output;
  std::string log_level = "info";
  fast_csm::MatchOptions options;
  IcpOptions  icp;
};

std::string ResolvePath(const std::string& p) {
  std::filesystem::path path(p);
  return path.is_absolute() ? p : (kProjectDir + "/" + p);
}

ExampleConfig LoadConfig(const std::string& path) {
  const YAML::Node root = YAML::LoadFile(path);
  ExampleConfig cfg;
  if (!root["w_map"] || !root["b_map"] || !root["output"]) {
    throw std::runtime_error(
        "config " + path + " must contain w_map, b_map, output");
  }
  cfg.w_map  = ResolvePath(root["w_map"].as<std::string>());
  cfg.b_map  = ResolvePath(root["b_map"].as<std::string>());
  cfg.output = ResolvePath(root["output"].as<std::string>());
  if (root["registered_output"]) {
    const auto s = root["registered_output"].as<std::string>();
    if (!s.empty()) cfg.registered_output = ResolvePath(s);
  }
  if (root["log_level"]) cfg.log_level = root["log_level"].as<std::string>();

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
  if (const auto i = root["icp_polish"]) {
    auto& p = cfg.icp;
    if (i["enabled"])                     p.enabled = i["enabled"].as<bool>();
    if (i["max_iterations"])              p.max_iterations = i["max_iterations"].as<int>();
    if (i["max_correspondence_distance"]) p.max_correspondence_distance = i["max_correspondence_distance"].as<double>();
    if (i["relative_fitness"])            p.relative_fitness = i["relative_fitness"].as<double>();
    if (i["relative_rmse"])               p.relative_rmse = i["relative_rmse"].as<double>();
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

// Open3D RegistrationICP polish.  Returns true iff the solver produced a
// usable solution (any positive fitness).  *T_out is the final transform;
// *fitness is the inlier fraction (Open3D's definition).
bool RunIcpPolishOpen3D(const open3d::geometry::PointCloud& w_cloud,
                        const open3d::geometry::PointCloud& b_cloud,
                        const Eigen::Matrix4d& T_init,
                        const IcpOptions& opts,
                        Eigen::Matrix4d* T_out, double* fitness) {
  namespace o3dreg = open3d::pipelines::registration;
  o3dreg::ICPConvergenceCriteria criteria(
      opts.relative_fitness, opts.relative_rmse, opts.max_iterations);
  const o3dreg::TransformationEstimationPointToPoint estimator;
  const auto res = o3dreg::RegistrationICP(
      b_cloud, w_cloud,
      opts.max_correspondence_distance,
      T_init, estimator, criteria);
  *T_out = res.transformation_;
  *fitness = res.fitness_;
  return res.fitness_ > 0.0;
}

void WriteRegisteredPcd(const std::string& path,
                        const open3d::geometry::PointCloud& b_cloud,
                        const Eigen::Matrix4d& w_T_b) {
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  Eigen::Affine3d aff(w_T_b);
  open3d::geometry::PointCloud registered = b_cloud;
  for (auto& p : registered.points_) p = aff * p;
  open3d::io::WritePointCloud(path, registered);
}

void WriteYaml(const std::string& path, const Eigen::Matrix4d& T) {
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  YAML::Emitter e;
  e.SetDoublePrecision(6);
  e << YAML::BeginMap;
  e << YAML::Key << "w_T_b";
  e << YAML::Value << YAML::Flow << YAML::BeginSeq;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      e << T(r, c);
  e << YAML::EndSeq;
  e << YAML::EndMap;
  std::ofstream out(path);
  if (!out) throw std::runtime_error("failed to open output: " + path);
  out << e.c_str() << "\n";
}

void PrintResult(const fast_csm::RegistrationResult& result,
                 bool ceres_enabled,
                 bool icp_enabled, double icp_time_s,
                 const Eigen::Matrix4d& T_final) {
  const double tx  = T_final(0, 3);
  const double ty  = T_final(1, 3);
  const double yaw = std::atan2(T_final(1, 0), T_final(0, 0));
  const double bnb_time   = result.registration_time_s;
  const double ceres_time = ceres_enabled ? result.refinement_time_s : 0.0;
  const double icp_time   = icp_enabled ? icp_time_s : 0.0;
  const double total_time = bnb_time + ceres_time + icp_time;

  std::cout << "=== Fast Correlative Scan Matching Result ===\n";
  std::cout << std::fixed << std::setprecision(3);
  std::cout << "Score (B&B):        " << result.score << "\n";
  std::cout << "Translation:        (" << tx << ", " << ty << ") m\n";
  std::cout << "Rotation:           " << yaw << " rad ("
            << yaw * 180.0 / kPi << " deg)\n";
  if (ceres_enabled) {
    std::cout << "Inlier ratio:       " << result.inlier_ratio << "\n";
  }
  std::cout << "\nTimings:\n";
  std::cout << "  B&B (rasterize+blur+precomp+match): " << bnb_time << " s\n";
  if (ceres_enabled)
    std::cout << "  Ceres refinement:                   " << ceres_time << " s\n";
  if (icp_enabled)
    std::cout << "  ICP polish (Open3D):                " << icp_time << " s\n";
  std::cout << "  -----------------------------------\n";
  std::cout << "  Total:                              " << total_time << " s\n";
  std::cout << "\nw_T_b (4x4):\n";
  std::cout << std::fixed << std::setprecision(4);
  for (int r = 0; r < 4; ++r) {
    std::cout << " ";
    for (int c = 0; c < 4; ++c) std::cout << " " << std::setw(8) << T_final(r, c);
    std::cout << "\n";
  }
}

}  // namespace

int main() {
  spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
  const std::string config_path = kProjectDir + "/example/example_config.yaml";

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

    spdlog::info("Loading b_map from {}", cfg.b_map);
    const auto b_cloud = LoadPcd(cfg.b_map);
    const auto b_points = ExtractXY(*b_cloud);
    spdlog::info("  {} points", b_points.size());

    const auto result =
        fast_csm::GlobalRegistration(w_points, b_points, cfg.options);
    if (!result.ok) {
      spdlog::error("No match above min_score = {}", cfg.options.min_score);
      return 2;
    }

    const bool ceres_enabled = cfg.options.ceres_refine.enabled;
    Eigen::Matrix4d T_out =
        ceres_enabled ? result.w_T_b_refined : result.w_T_b;

    double icp_time_s = 0.0;
    if (cfg.icp.enabled) {
      spdlog::stopwatch sw_icp;
      Eigen::Matrix4d T_icp;
      double fitness = 0.0;
      const bool ok = RunIcpPolishOpen3D(*w_cloud, *b_cloud, T_out, cfg.icp,
                                         &T_icp, &fitness);
      icp_time_s = sw_icp.elapsed().count();
      if (ok) {
        const double dt = (T_icp.block<2, 1>(0, 3) -
                           T_out.block<2, 1>(0, 3)).norm();
        const double dr_deg =
            std::atan2(T_icp(1, 0), T_icp(0, 0)) * 180.0 / kPi -
            std::atan2(T_out(1, 0), T_out(0, 0)) * 180.0 / kPi;
        spdlog::info("ICP polish (Open3D): {:.3}s, fitness={:.4f}, "
                     "Δt={:.4f} m, Δθ={:+.3f} deg",
                     sw_icp, fitness, dt, dr_deg);
        T_out = T_icp;
      } else {
        spdlog::warn("ICP polish: no usable solution; keeping pre-ICP pose");
      }
    }

    PrintResult(result, ceres_enabled, cfg.icp.enabled, icp_time_s, T_out);
    WriteYaml(cfg.output, T_out);
    spdlog::info("Wrote {}", cfg.output);
    if (!cfg.registered_output.empty()) {
      WriteRegisteredPcd(cfg.registered_output, *b_cloud, T_out);
      spdlog::info("Wrote registered cloud: {}  ({} points)",
                   cfg.registered_output, b_cloud->points_.size());
    }
    return 0;
  } catch (const std::exception& e) {
    spdlog::error("Fatal: {}", e.what());
    return 1;
  }
}
