# fast_csm

**2D Fast Correlative Scan Matching for global localization in 2D maps.**

Standalone C++17 port of Olson 2009 / Cartographer's
`FastCorrelativeScanMatcher2D` with optional Ceres sub-cell refinement and
optional Open3D ICP polish.  No protobuf, glog, ROS, or absl dependency on
the library itself — Eigen is the only public dependency.

## What it does

Given:

- a 2D map point cloud `w_pts` (world frame), and
- a 2D body-frame scan `b_pts`,

it returns the rigid transform `w_T_b` such that `w_p = w_T_b · b_p`,
together with a matching score in `[0, 1]`.

Pipeline:

1. **Branch-and-bound** over a multi-resolution occupancy-grid stack
   (Cartographer's algorithm, ported standalone). Globally searches the
   map and the full ±π orientation range — *no prior needed*.
2. **Ceres sub-cell refinement** (optional, build with
   `FAST_CSM_USE_CERES=ON`) — bicubic-interpolated probability + Huber loss.
3. **Open3D ICP polish** (optional, in the example layer only) — per-point
   correspondence search seeded with the Ceres-refined pose.

## When to use it

| Use case | fast_csm | Comment |
|---|---|---|
| **Initial pose** at startup, no prior | ✅ Best fit | Branch-and-bound globally searches the map. No other library in this stack does this. |
| **Re-localization** after lost lock or kidnapped-robot | ✅ Best fit | Same B&B path, ~100–300 ms. |
| **Per-frame tracking** at LiDAR rate | ⚠️ See below | OnlineLocalTracker is provided, but a point-to-plane matcher (e.g. [rovislam2d]) will produce tighter residuals on real LiDAR. Probability-grid matching loses direction info that point-to-plane normals keep. |

**Recommended split-of-labor with rovislam2d:**

```cpp
// Frame 0: bootstrap with fast_csm (no prior).
auto r = fast_csm::GlobalRegistration(map_pts, first_scan_pts);

// Convert to manif::SE2d, hand off to rovislam2d for tracking.
const auto& T = r.w_T_b_refined;
const double yaw = std::atan2(T(1, 0), T(0, 0));
manif::SE2d w_T_b_init(T(0, 3), T(1, 3), yaw);

rovi::RoviSlam2D rovi;
rovi.Init(rovi_yaml_path);
rovi.SetInitialPose(w_T_b_init);

// Frames 1+: per-frame tracking lives in rovislam2d.
for (each scan + IMU yaw delta) {
  manif::SE2d bm1_T_b(0, 0, yaw_delta);
  auto [w_T_b, w_T_b_filtered] =
      rovi.ProcessPointcloud2DFiltered(scan, bm1_T_b);
}
```

## Convention

Uses the standard `[to]_T_[from]` notation:

```
w_p = w_T_b · b_p
```

i.e. `w_T_b` is the **pose of body in world**.  Same convention as
rovislam2d.

The flipped row-major grid layout from Cartographer is preserved
internally — see `include/fast_csm/types.h` for the documented convention,
and the public matcher boundary still returns `w_T_b` in the
above sense.

## Build

Inside the dev container at `/root/workspaece/fast_csm`:

```bash
mkdir -p build && cd build
cmake \
  -DFAST_CSM_USE_CERES=ON \
  -DFAST_CSM_BUILD_EXAMPLE=ON \
  -DFAST_CSM_BUILD_TESTS=ON \
  ..
make -j8
```

All three options default to **OFF** so that consuming projects only build
the library.  The library itself has no PCL or Open3D dependency.

## Use as a library

fast_csm is designed to drop into a parent CMake project without any install
step.  The exported target is `fast_csm::fast_csm`.  Eigen is the only
transitive dependency the consumer inherits (PUBLIC); spdlog is vendored and
kept PRIVATE.

### Option A — vendored / git submodule (`add_subdirectory`)

Drop the source tree under your project (e.g. `third_party/fast_csm/`) or
add it as a submodule, then in your `CMakeLists.txt`:

```cmake
# Optional: toggle features BEFORE add_subdirectory.  All default OFF, so if
# you don't need Ceres refinement just omit these.
set(FAST_CSM_USE_CERES     ON CACHE BOOL "" FORCE)   # sub-cell refinement
# set(FAST_CSM_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)  # default OFF
# set(FAST_CSM_BUILD_TESTS   OFF CACHE BOOL "" FORCE)  # default OFF

add_subdirectory(third_party/fast_csm)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE fast_csm::fast_csm)
```

### Option B — remote fetch (`FetchContent`)

No copy-in, no submodule — let CMake grab it at configure time:

```cmake
include(FetchContent)
FetchContent_Declare(
  fast_csm
  GIT_REPOSITORY https://your-host/fast_csm.git
  GIT_TAG        main            # or a specific commit/tag
)
# Propagate options before MakeAvailable (same as Option A).
set(FAST_CSM_USE_CERES ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(fast_csm)

target_link_libraries(my_app PRIVATE fast_csm::fast_csm)
```

### Requirements on the consuming project

| You need…                      | Requirement on your project                                  |
|---|---|
| The library itself             | `find_package(Eigen3 REQUIRED)` will be called by fast_csm   |
| `FAST_CSM_USE_CERES=ON`        | Ceres must be findable via `find_package(Ceres REQUIRED)`    |
| `FAST_CSM_BUILD_EXAMPLE=ON` or `_TESTS=ON` | Open3D and yaml-cpp must be installed           |
| C++ standard                   | C++17 or later (the target sets `cxx_std_17` PUBLIC)         |

All `FAST_CSM_*` options default OFF, so a bare `add_subdirectory` builds
only the library — no Open3D, no Ceres, no yaml-cpp pulled in.

### In your code

```cpp
#include <fast_csm/registration.h>

std::vector<Eigen::Vector2d> w_pts = ...;     // map (world frame)
std::vector<Eigen::Vector2d> b_pts = ...;     // scan (body frame)

fast_csm::MatchOptions opts;
opts.resolution = 0.05;                       // meters per cell
opts.angular_step_size_override = 0.005;      // ~0.3°; 0 = auto

auto r = fast_csm::GlobalRegistration(w_pts, b_pts, opts);
if (r.ok) {
  Eigen::Matrix4d w_T_b = r.w_T_b;            // 4x4 SE(2)-in-SE(3)
  // r.w_T_b_refined  — populated when ceres_refine.enabled = true
  // r.score          — matching score [0, 1]
  // r.inlier_ratio   — fraction of scan agreeing with map
  // r.registration_time_s, r.refinement_time_s
}
```

There's also an `Eigen::Matrix<double, 2, Dynamic>` overload (column-major
2×N) for callers using matrix-typed point sets.

## Library dependencies

| Visibility | Required | Optional |
|---|---|---|
| **PUBLIC** | Eigen3 | — |
| **PRIVATE** | (vendored spdlog) | OpenMP, Ceres (`FAST_CSM_USE_CERES=ON`) |

Examples and tests additionally need:

- **Open3D** (PCD I/O, ICP polish, viewer).
- **yaml-cpp** (config files, YAML output).

These are gated behind `FAST_CSM_BUILD_EXAMPLE` / `FAST_CSM_BUILD_TESTS`.

## Examples

```
example/fast_csm_register.cpp           — one-shot registration from yaml config.
example/online_tracker_example.cpp      — minimal OnlineLocalTracker demo.
example/slam_dataset_runner.cpp         — full dataset loop (gyro yaw, live
                                          Open3D viewer, ICP polish, FPS readout).
```

Each ships with its own yaml config in `example/`.

## Tests

`test/test_registration.cpp` runs 7 cases against the synthetic + real PCDs
in `pcd_files/` and exits 0 iff all pass.

```bash
./build/test_registration
```

## Tools

```
tools/visualize_registration.py         — overlay the map and the registered scan
                                          in matplotlib (requires open3d, matplotlib).
```

## File layout

```
fast_csm/
├── include/fast_csm/
│   ├── types.h                # MatchOptions, MapLimits, CeresRefineOptions
│   ├── occupancy_grid.h       # rasterization + Gaussian blur
│   ├── precomputation_grid.h  # multi-res max-pool stack (Cartographer-style)
│   ├── scan_matcher.h         # B&B FastCorrelativeScanMatcher2D
│   ├── registration.h         # GlobalRegistration() one-call API
│   └── online_tracker.h       # OnlineLocalTracker (per-frame state class)
├── src/
│   ├── occupancy_grid.cpp
│   ├── precomputation_grid.cpp
│   ├── scan_matcher.cpp
│   ├── registration.cpp
│   ├── online_tracker.cpp
│   ├── ceres_refiner.{h,cpp}        # only built when FAST_CSM_USE_CERES=ON
│   └── spdlog/                      — vendored, header-only, PRIVATE to library
├── example/
│   ├── fast_csm_register.cpp + example_config.yaml
│   ├── online_tracker_example.cpp + online_tracker_config.yaml
│   └── slam_dataset_runner.cpp + slam_dataset_runner_config.yaml
├── test/
│   ├── test_registration.cpp        — 7-case suite (gating)
│   └── test_registration_api.cpp    — overload smoke test
├── tools/
│   └── visualize_registration.py    — matplotlib overlay
├── pcd_files/
│   ├── w_map.pcd, b_map.pcd
│   └── ground_truth_w_T_b.yaml
├── data/
│   └── slam_data{1,2}/              — long sequences for slam_dataset_runner
└── CMakeLists.txt
```

## Notes for porting to another project

- The library target is `fast_csm::fast_csm` (alias of `fast_csm`).
- C++17 is enforced via `target_compile_features(fast_csm PUBLIC cxx_std_17)`
  but only set as a global default when fast_csm is the top-level project.
- All CMake options are namespaced (`FAST_CSM_*`) and default OFF.
- The vendored `src/spdlog/` is linked as a PRIVATE interface library
  (`fast_csm_spdlog`); downstream code does not pick it up transitively.
- No PCL dependency anywhere.

[rovislam2d]: ../agent_drive/rovislam2d
# fast_csm
