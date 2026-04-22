// SLAM dataset runner for OnlineLocalTracker.
//
// Mirrors the per-frame loop of
// rovislam2d/example/rovislam2d_example.cpp:
//   1. Read pose from odom.txt, compute relative YAW (gyro-only convention).
//   2. Read mergedpointcloud.pcd (body-frame scan).
//   3. tracker.TrackWithYawDelta(scan, yaw_delta).
//   4. (Optional) Open3D ICP polish; pose pushed back into the tracker so
//      the next frame's prior benefits from it.
//   5. Live Open3D viewer: map (gray) + registered scan (green) + robot axis
//      + accumulated trajectory.
//
// All paths in the yaml are resolved relative to FAST_CSM_PROJECT_DIR.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <open3d/io/PointCloudIO.h>
#include <open3d/geometry/LineSet.h>
#include <open3d/geometry/PointCloud.h>
#include <open3d/geometry/TriangleMesh.h>
#include <open3d/pipelines/registration/Registration.h>
#include <open3d/pipelines/registration/TransformationEstimation.h>
#include <open3d/visualization/visualizer/Visualizer.h>

#include <yaml-cpp/yaml.h>

#include "fast_csm/online_tracker.h"

#include "spdlog/spdlog.h"
#include "spdlog/stopwatch.h"

namespace fs = std::filesystem;

namespace {

constexpr double kPi = 3.14159265358979323846;
const std::string kProjectDir = FAST_CSM_PROJECT_DIR;

struct IcpOptions {
  bool   enabled = false;
  int    max_iterations = 30;
  double max_correspondence_distance = 0.3;
  double relative_fitness = 1e-6;
  double relative_rmse = 1e-6;
};

struct ExampleConfig {
  std::string dataset_dir;
  bool visualize = true;
  int  max_frames = 0;
  int  frame_skip = 0;
  std::string trajectory_csv;
  std::string log_level = "info";
  fast_csm::OnlineTrackerOptions tracker;
  IcpOptions icp;
};

std::string ResolvePath(const std::string& p) {
  fs::path path(p);
  return path.is_absolute() ? p : (kProjectDir + "/" + p);
}

ExampleConfig LoadConfig(const std::string& path) {
  const YAML::Node root = YAML::LoadFile(path);
  ExampleConfig cfg;
  if (!root["dataset_dir"]) {
    throw std::runtime_error("config must contain dataset_dir");
  }
  cfg.dataset_dir = ResolvePath(root["dataset_dir"].as<std::string>());
  if (root["visualize"])  cfg.visualize  = root["visualize"].as<bool>();
  if (root["max_frames"]) cfg.max_frames = root["max_frames"].as<int>();
  if (root["frame_skip"]) cfg.frame_skip = root["frame_skip"].as<int>();
  if (root["log_level"])  cfg.log_level  = root["log_level"].as<std::string>();
  if (root["trajectory_csv"]) {
    const auto s = root["trajectory_csv"].as<std::string>();
    if (!s.empty()) cfg.trajectory_csv = ResolvePath(s);
  }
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

double WrapPi(double a) {
  while (a >  kPi) a -= 2.0 * kPi;
  while (a < -kPi) a += 2.0 * kPi;
  return a;
}

double YawFromQuaternion(double qz, double qw) {
  // 2D yaw is 2 * atan2(qz, qw) for a unit quaternion whose imaginary part
  // is along Z.  Robust enough for the planar case.
  return 2.0 * std::atan2(qz, qw);
}

struct OdomPose {
  double tx = 0.0;
  double ty = 0.0;
  double yaw_rad = 0.0;
};

OdomPose ParseOdom(const fs::path& odom_txt) {
  OdomPose o;
  YAML::Node n = YAML::LoadFile(odom_txt.string());
  if (n["Position"]) {
    o.tx = n["Position"]["x"].as<double>(0.0);
    o.ty = n["Position"]["y"].as<double>(0.0);
  }
  // yaml-cpp accepts "Orientation (quaternion)" as a literal string key.
  const auto q = n["Orientation (quaternion)"];
  if (q) {
    const double qz = q["z"].as<double>(0.0);
    const double qw = q["w"].as<double>(1.0);
    o.yaw_rad = YawFromQuaternion(qz, qw);
  }
  return o;
}

struct DatasetFrame {
  std::string ts;
  fs::path pcd_path;
  fs::path odom_path;
};

std::vector<DatasetFrame> ListFrames(const fs::path& pointcloud_odom_dir) {
  std::vector<DatasetFrame> out;
  if (!fs::is_directory(pointcloud_odom_dir)) {
    throw std::runtime_error("not a directory: " + pointcloud_odom_dir.string());
  }
  for (const auto& entry : fs::directory_iterator(pointcloud_odom_dir)) {
    if (!entry.is_directory()) continue;
    DatasetFrame f;
    f.ts        = entry.path().filename().string();
    f.pcd_path  = entry.path() / "mergedpointcloud.pcd";
    f.odom_path = entry.path() / "odom.txt";
    if (fs::exists(f.pcd_path) && fs::exists(f.odom_path)) {
      out.push_back(std::move(f));
    }
  }
  // 16-digit timestamp ints — lex sort == numeric sort.
  std::sort(out.begin(), out.end(),
            [](const DatasetFrame& a, const DatasetFrame& b) { return a.ts < b.ts; });
  return out;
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

// Open3D RegistrationICP polish.  Same b->w semantics as the rest of the
// codebase (source = b, target = w).  *fitness is Open3D's inlier fraction.
bool RunIcpPolish(const open3d::geometry::PointCloud& w_cloud,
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

// Lightweight Open3D viewer: map (static, gray) + registered scan
// (overwritten each frame, green) + robot axis (RGB) + trajectory polyline.
class TrackerViewer {
 public:
  bool Init(const std::string& title, int width = 1280, int height = 800,
            double axis_size_m = 0.5) {
    axis_size_m_ = axis_size_m;
    if (!vis_.CreateVisualizerWindow(title, width, height)) {
      spdlog::warn("Open3D Visualizer init failed (likely no display); "
                   "continuing without visualization.");
      return false;
    }
    initialized_ = true;
    return true;
  }

  void SetMap(const open3d::geometry::PointCloud& map_cloud) {
    map_ = std::make_shared<open3d::geometry::PointCloud>(map_cloud);
    map_->PaintUniformColor({0.55, 0.55, 0.55});
    if (initialized_) vis_.AddGeometry(map_);
  }

  void Update(const Eigen::Isometry2d& w_T_b,
              const open3d::geometry::PointCloud& b_cloud) {
    if (!initialized_) return;

    // 1. Registered scan (transform b_cloud by w_T_b, color green).
    if (!scan_) {
      scan_ = std::make_shared<open3d::geometry::PointCloud>();
      vis_.AddGeometry(scan_);
    }
    scan_->points_.clear();
    scan_->points_.reserve(b_cloud.points_.size());
    const Eigen::Matrix2d R = w_T_b.linear();
    const Eigen::Vector2d t = w_T_b.translation();
    for (const auto& p : b_cloud.points_) {
      const Eigen::Vector2d wp = R * Eigen::Vector2d(p.x(), p.y()) + t;
      scan_->points_.emplace_back(wp.x(), wp.y(), 0.0);
    }
    scan_->PaintUniformColor({0.1, 0.85, 0.2});
    vis_.UpdateGeometry(scan_);

    // 2. Robot axis (RGB coordinate frame at current pose, lifted to 3D).
    if (!axis_) {
      axis_ = open3d::geometry::TriangleMesh::CreateCoordinateFrame(axis_size_m_);
      vis_.AddGeometry(axis_);
    }
    auto fresh = open3d::geometry::TriangleMesh::CreateCoordinateFrame(axis_size_m_);
    Eigen::Matrix4d T4 = Eigen::Matrix4d::Identity();
    T4.block<2, 2>(0, 0) = w_T_b.linear();
    T4.block<2, 1>(0, 3) = w_T_b.translation();
    fresh->Transform(T4);
    *axis_ = *fresh;
    vis_.UpdateGeometry(axis_);

    // 3. Trajectory polyline (extend with current pose).
    traj_pts_.emplace_back(w_T_b.translation().x(),
                           w_T_b.translation().y(), 0.0);
    if (traj_pts_.size() >= 2) {
      if (!traj_) {
        traj_ = std::make_shared<open3d::geometry::LineSet>();
        vis_.AddGeometry(traj_);
      }
      traj_->points_ = traj_pts_;
      traj_->lines_.clear();
      traj_->lines_.reserve(traj_pts_.size() - 1);
      for (size_t i = 1; i < traj_pts_.size(); ++i) {
        traj_->lines_.emplace_back(static_cast<int>(i - 1),
                                   static_cast<int>(i));
      }
      traj_->colors_.assign(traj_->lines_.size(),
                            Eigen::Vector3d(0.95, 0.15, 0.15));
      vis_.UpdateGeometry(traj_);
    }
  }

  void Render() {
    if (!initialized_) return;
    vis_.PollEvents();
    vis_.UpdateRender();
  }

  void Close() {
    if (initialized_) vis_.DestroyVisualizerWindow();
    initialized_ = false;
  }

 private:
  open3d::visualization::Visualizer vis_;
  bool initialized_ = false;
  double axis_size_m_ = 0.5;
  std::shared_ptr<open3d::geometry::PointCloud>   map_;
  std::shared_ptr<open3d::geometry::PointCloud>   scan_;
  std::shared_ptr<open3d::geometry::TriangleMesh> axis_;
  std::shared_ptr<open3d::geometry::LineSet>      traj_;
  std::vector<Eigen::Vector3d>                    traj_pts_;
};

}  // namespace

int main() {
  spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");

  const std::string config_path =
      kProjectDir + "/example/slam_dataset_runner_config.yaml";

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
    const fs::path map_path  = fs::path(cfg.dataset_dir) / "map.pcd";
    const fs::path frames_dir = fs::path(cfg.dataset_dir) / "pointcloud_odom";
    spdlog::info("Map:      {}", map_path.string());
    spdlog::info("Frames:   {}", frames_dir.string());

    // Kept around for ICP polish target; tracker gets the 2-D xy extract.
    const auto map_cloud = LoadPcd(map_path.string());
    spdlog::info("  map points: {}", map_cloud->points_.size());

    const auto frames = ListFrames(frames_dir);
    if (frames.empty()) {
      spdlog::error("No frames found in {}", frames_dir.string());
      return 1;
    }
    int total_frames = static_cast<int>(frames.size());
    if (cfg.max_frames > 0 && cfg.max_frames < total_frames) {
      total_frames = cfg.max_frames;
    }
    spdlog::info("  frames: {} (using {})", frames.size(), total_frames);

    fast_csm::OnlineLocalTracker tracker;
    tracker.Init(ExtractXY(*map_cloud), cfg.tracker);

    TrackerViewer viewer;
    bool viz_active = false;
    if (cfg.visualize) {
      viz_active = viewer.Init("fast_csm OnlineLocalTracker", 1280, 800, 0.6);
      if (viz_active) viewer.SetMap(*map_cloud);
    }

    std::ofstream csv;
    if (!cfg.trajectory_csv.empty()) {
      const auto parent = fs::path(cfg.trajectory_csv).parent_path();
      if (!parent.empty()) fs::create_directories(parent);
      csv.open(cfg.trajectory_csv);
      if (!csv) {
        spdlog::warn("Failed to open trajectory CSV: {}", cfg.trajectory_csv);
      } else {
        csv << "ts,x,y,yaw_deg,score,inlier_ratio,"
               "track_ms,icp_ms,total_ms,used_global\n";
      }
    }

    double sum_ms = 0.0, min_ms = std::numeric_limits<double>::max(),
           max_ms = std::numeric_limits<double>::min();
    int    successful = 0;
    int    max_idx = 0;

    bool   have_prev_yaw = false;
    double prev_yaw_world = 0.0;

    const int step = cfg.frame_skip > 0 ? (cfg.frame_skip + 1) : 1;
    spdlog::info("Tracking {} frames (step={})", total_frames, step);

    for (int i = 0; i < total_frames; i += step) {
      const auto& f = frames[i];

      OdomPose odom;
      try {
        odom = ParseOdom(f.odom_path);
      } catch (const std::exception& e) {
        spdlog::warn("frame {}: failed to parse odom ({})", i, e.what());
        continue;
      }
      double yaw_delta = 0.0;
      if (have_prev_yaw) yaw_delta = WrapPi(odom.yaw_rad - prev_yaw_world);

      auto b_cloud = LoadPcd(f.pcd_path.string());
      auto b_pts   = ExtractXY(*b_cloud);

      // ---- Tracker: B&B + Ceres refine.
      const auto r = tracker.TrackWithYawDelta(b_pts, yaw_delta);
      if (!r.ok) {
        spdlog::warn("frame {}: match failed (score below threshold)", i);
        prev_yaw_world = odom.yaw_rad;
        have_prev_yaw  = true;
        continue;
      }
      const double track_ms = r.process_time_s * 1000.0;

      // ---- Optional ICP polish.  Polished pose pushed back into the
      // tracker so next frame's prior uses it.
      Eigen::Isometry2d final_pose = r.w_T_b;
      double icp_ms = 0.0;
      double icp_fitness = 0.0;
      bool   icp_ran = false;
      if (cfg.icp.enabled) {
        Eigen::Matrix4d T_init = Eigen::Matrix4d::Identity();
        T_init.block<2, 2>(0, 0) = r.w_T_b.linear();
        T_init.block<2, 1>(0, 3) = r.w_T_b.translation();

        spdlog::stopwatch sw_icp;
        Eigen::Matrix4d T_icp;
        const bool icp_ok = RunIcpPolish(*map_cloud, *b_cloud, T_init,
                                         cfg.icp, &T_icp, &icp_fitness);
        icp_ms = sw_icp.elapsed().count() * 1000.0;
        icp_ran = true;

        if (icp_ok) {
          final_pose.linear()      = T_icp.block<2, 2>(0, 0);
          final_pose.translation() = T_icp.block<2, 1>(0, 3);
          tracker.SetInitialPose(final_pose);
        }
      }

      const double total_ms = track_ms + icp_ms;
      const double fps      = (total_ms > 0.0) ? (1000.0 / total_ms) : 0.0;
      sum_ms += total_ms;
      min_ms = std::min(min_ms, total_ms);
      if (total_ms > max_ms) { max_ms = total_ms; max_idx = i; }
      ++successful;

      const double tx     = final_pose.translation().x();
      const double ty     = final_pose.translation().y();
      const double yaw_dg = std::atan2(final_pose.linear()(1, 0),
                                       final_pose.linear()(0, 0)) * 180.0 / kPi;

      if (icp_ran) {
        spdlog::info("frame {:>4} {} score={:.3f} inlier={:.3f} "
                     "t=({:+.3f},{:+.3f}) yaw={:+.2f} dt_imu={:+.2f}deg  "
                     "track={:.2f}ms icp={:.2f}ms(fit={:.3f}) "
                     "total={:.2f}ms ({:.1f} FPS)",
                     i, r.used_global_search ? "[GLOBAL]" : "[ local]",
                     r.score, r.inlier_ratio, tx, ty, yaw_dg,
                     yaw_delta * 180.0 / kPi,
                     track_ms, icp_ms, icp_fitness, total_ms, fps);
      } else {
        spdlog::info("frame {:>4} {} score={:.3f} inlier={:.3f} "
                     "t=({:+.3f},{:+.3f}) yaw={:+.2f} dt_imu={:+.2f}deg  "
                     "total={:.2f}ms ({:.1f} FPS)",
                     i, r.used_global_search ? "[GLOBAL]" : "[ local]",
                     r.score, r.inlier_ratio, tx, ty, yaw_dg,
                     yaw_delta * 180.0 / kPi, total_ms, fps);
      }

      if (csv) {
        csv << f.ts << ',' << std::fixed << std::setprecision(6)
            << tx << ',' << ty << ',' << yaw_dg << ','
            << r.score << ',' << r.inlier_ratio << ','
            << track_ms << ',' << icp_ms << ',' << total_ms << ','
            << (r.used_global_search ? 1 : 0) << '\n';
      }

      if (viz_active) {
        viewer.Update(final_pose, *b_cloud);
        viewer.Render();
      }

      prev_yaw_world = odom.yaw_rad;
      have_prev_yaw  = true;
    }

    if (csv) csv.close();

    if (successful > 0) {
      const double avg = sum_ms / successful;
      std::cout << "\n=== Summary (total per-frame = tracker + "
                << (cfg.icp.enabled ? "ICP polish" : "(no ICP)") << ") ===\n"
                << "Frames processed:    " << successful << " / "
                << (total_frames / step) << "\n"
                << std::fixed << std::setprecision(2)
                << "Avg total: " << avg     << " ms  (" << 1000.0 / avg     << " FPS)\n"
                << "Min total: " << min_ms  << " ms  (" << 1000.0 / min_ms  << " FPS)\n"
                << "Max total: " << max_ms  << " ms  (" << 1000.0 / max_ms
                << " FPS)  at frame " << max_idx << "\n";
    }

    if (viz_active) viewer.Close();
    return 0;
  } catch (const std::exception& e) {
    spdlog::error("Fatal: {}", e.what());
    return 1;
  }
}
