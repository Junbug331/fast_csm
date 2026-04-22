// Smoke test: verify fast_csm::GlobalRegistration() overloads compile and
// produce the expected w_T_b on the real data pair
// (pcd_files/w_map.pcd, b_map.pcd).
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>

#include <open3d/io/PointCloudIO.h>
#include <open3d/geometry/PointCloud.h>

#include "fast_csm/registration.h"

namespace {

std::shared_ptr<open3d::geometry::PointCloud> LoadPcd(const std::string& path) {
  auto cloud = open3d::io::CreatePointCloudFromFile(path);
  if (!cloud || cloud->IsEmpty()) {
    throw std::runtime_error("failed to load PCD: " + path);
  }
  return cloud;
}

std::vector<Eigen::Vector2d> LoadVec(const std::string& path) {
  const auto c = LoadPcd(path);
  std::vector<Eigen::Vector2d> out;
  out.reserve(c->points_.size());
  for (const auto& p : c->points_) out.emplace_back(p.x(), p.y());
  return out;
}

Eigen::Matrix<double, 2, Eigen::Dynamic> LoadMat(const std::string& path) {
  const auto c = LoadPcd(path);
  Eigen::Matrix<double, 2, Eigen::Dynamic> out(2, c->points_.size());
  for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(c->points_.size()); ++i) {
    out(0, i) = c->points_[i].x();
    out(1, i) = c->points_[i].y();
  }
  return out;
}

}  // namespace

int main() {
  const std::string w_path = std::string(FAST_CSM_PROJECT_DIR) + "/pcd_files/w_map.pcd";
  const std::string b_path = std::string(FAST_CSM_PROJECT_DIR) + "/pcd_files/b_map.pcd";

  fast_csm::MatchOptions opts;
  opts.angular_step_size_override = 0.005;

  std::cout << "== vector<Vector2d> overload ==\n";
  {
    auto w = LoadVec(w_path), b = LoadVec(b_path);
    const auto r = fast_csm::GlobalRegistration(w, b, opts);
    std::cout << "ok=" << r.ok << " score=" << r.score
              << " time=" << r.registration_time_s << " s\n"
              << "w_T_b =\n" << std::fixed << std::setprecision(4)
              << r.w_T_b << "\n";
  }

  std::cout << "\n== Matrix<double,2,Dynamic> overload ==\n";
  {
    auto w = LoadMat(w_path), b = LoadMat(b_path);
    const auto r = fast_csm::GlobalRegistration(w, b, opts);
    std::cout << "ok=" << r.ok << " score=" << r.score
              << " time=" << r.registration_time_s << " s\n"
              << "w_T_b =\n" << std::fixed << std::setprecision(4)
              << r.w_T_b << "\n";
  }
  return 0;
}
