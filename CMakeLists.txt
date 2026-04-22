cmake_minimum_required(VERSION 3.16)
project(fast_csm CXX)

# -----------------------------------------------------------------------------
# Options.  All default OFF so that `add_subdirectory(fast_csm)` from a parent
# project builds only the library, not the example or tests, and does not
# pull in any optional dependency.
# -----------------------------------------------------------------------------
option(FAST_CSM_BUILD_EXAMPLE "Build fast_csm example executables" OFF)
option(FAST_CSM_BUILD_TESTS   "Build fast_csm tests"               OFF)
option(FAST_CSM_USE_CERES     "Enable Ceres-based pose refinement" OFF)

# -----------------------------------------------------------------------------
# C++17.  Only set globally when fast_csm is the top-level project so that an
# embedding parent can pick its own C++ standard (subject to >= 17).
# -----------------------------------------------------------------------------
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
endif()

# -----------------------------------------------------------------------------
# Core library dependency.  Eigen is the only PUBLIC dependency.
# -----------------------------------------------------------------------------
find_package(Eigen3 REQUIRED)
find_package(OpenMP)

# -----------------------------------------------------------------------------
# Vendored spdlog (header-only, PRIVATE to the library so consumers don't pick
# it up transitively).  Headers live at ./src/spdlog/*.h so the include root
# is ./src (which makes `#include <spdlog/spdlog.h>` resolve correctly).
# -----------------------------------------------------------------------------
add_library(fast_csm_spdlog INTERFACE)
target_include_directories(fast_csm_spdlog INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)
# spdlog/common.h defaults to header-only mode when SPDLOG_COMPILED_LIB
# is not set, so no SPDLOG_HEADER_ONLY define is needed (and adding one
# triggers -Wmacro-redefined).

# -----------------------------------------------------------------------------
# Library target.
# -----------------------------------------------------------------------------
add_library(fast_csm
  src/occupancy_grid.cpp
  src/precomputation_grid.cpp
  src/scan_matcher.cpp
  src/registration.cpp
  src/online_tracker.cpp
)
add_library(fast_csm::fast_csm ALIAS fast_csm)

target_include_directories(fast_csm
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(fast_csm PUBLIC cxx_std_17)
target_link_libraries(fast_csm
  PUBLIC
    Eigen3::Eigen
  PRIVATE
    fast_csm_spdlog
)
if(OpenMP_CXX_FOUND)
  target_link_libraries(fast_csm PRIVATE OpenMP::OpenMP_CXX)
endif()

# -----------------------------------------------------------------------------
# Optional Ceres pose refinement.  Compiled in only when FAST_CSM_USE_CERES
# is ON (and Ceres is found).  Library exposes the same RegistrationResult
# fields either way; refinement just becomes a no-op when the library is
# built without Ceres.
# -----------------------------------------------------------------------------
if(FAST_CSM_USE_CERES)
  find_package(Ceres REQUIRED)
  target_sources(fast_csm PRIVATE src/ceres_refiner.cpp)
  target_link_libraries(fast_csm PRIVATE Ceres::ceres)
  target_compile_definitions(fast_csm PRIVATE FAST_CSM_USE_CERES=1)
endif()

# -----------------------------------------------------------------------------
# Example / test dependencies.  Open3D is the only I/O backend (PCD load,
# PCD write, ICP polish).  Open3D pulls Eigen + a static-linked TBB + the
# usual Open3D third-party stack; the library itself is fine without it.
# -----------------------------------------------------------------------------
if(FAST_CSM_BUILD_EXAMPLE OR FAST_CSM_BUILD_TESTS)
  find_package(Open3D REQUIRED)
  find_package(yaml-cpp REQUIRED)
endif()

# -----------------------------------------------------------------------------
# Example: one-shot global registration with optional Ceres + ICP.
# -----------------------------------------------------------------------------
if(FAST_CSM_BUILD_EXAMPLE)
  add_executable(fast_csm_register example/fast_csm_register.cpp)
  target_link_libraries(fast_csm_register
    PRIVATE
      fast_csm::fast_csm
      fast_csm_spdlog
      Open3D::Open3D
      yaml-cpp
  )
  target_compile_definitions(fast_csm_register PRIVATE
    FAST_CSM_PROJECT_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )

  # Online tracker examples (one self-contained, one dataset-driven).
  add_executable(online_tracker_example example/online_tracker_example.cpp)
  target_link_libraries(online_tracker_example
    PRIVATE
      fast_csm::fast_csm
      fast_csm_spdlog
      Open3D::Open3D
      yaml-cpp
  )
  target_compile_definitions(online_tracker_example PRIVATE
    FAST_CSM_PROJECT_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )

  add_executable(slam_dataset_runner example/slam_dataset_runner.cpp)
  target_link_libraries(slam_dataset_runner
    PRIVATE
      fast_csm::fast_csm
      fast_csm_spdlog
      Open3D::Open3D
      yaml-cpp
  )
  target_compile_definitions(slam_dataset_runner PRIVATE
    FAST_CSM_PROJECT_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
endif()

# -----------------------------------------------------------------------------
# Tests.
# -----------------------------------------------------------------------------
if(FAST_CSM_BUILD_TESTS)
  enable_testing()

  add_executable(test_registration test/test_registration.cpp)
  target_link_libraries(test_registration
    PRIVATE
      fast_csm::fast_csm
      fast_csm_spdlog
      Open3D::Open3D
      yaml-cpp
  )
  target_compile_definitions(test_registration PRIVATE
    FAST_CSM_PROJECT_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(NAME test_registration COMMAND test_registration)

  add_executable(test_registration_api test/test_registration_api.cpp)
  target_link_libraries(test_registration_api
    PRIVATE
      fast_csm::fast_csm
      Open3D::Open3D
  )
  target_compile_definitions(test_registration_api PRIVATE
    FAST_CSM_PROJECT_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(NAME test_registration_api COMMAND test_registration_api)
endif()
