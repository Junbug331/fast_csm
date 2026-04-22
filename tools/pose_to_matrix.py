#!/usr/bin/env python3
"""
Convert 2D pose (x, y, yaw) to 4x4 homogeneous transformation matrix.

Usage:
  1. Set b_xi_l0 below (required): [x, y, yaw_rad]
  2. Optionally set b_xi_l1: [x, y, yaw_rad]  (set to None to skip)
  3. Run: python3 tools/pose_to_matrix.py

Output is formatted for direct copy-paste into YAML config files.
"""

import numpy as np

# =====================================================================
#  EDIT THESE VALUES
# =====================================================================

# Pose of LiDAR 0 w.r.t. base frame: [x, y, yaw_rad]
b_xi_l0 = [-0.3716, 0.2604, 0.7947]

# Pose of LiDAR 1 w.r.t. base frame: [x, y, yaw_rad]  (set to None to skip)
b_xi_l1 = [0.3782, -0.2042, -2.3627]

# =====================================================================
#  DO NOT EDIT BELOW
# =====================================================================


def pose2d_to_M44(xi):
    """Convert [x, y, yaw_rad] to a proper 4x4 homogeneous matrix.

    Uses scipy Rotation to guarantee a normalized rotation matrix.
    """
    x, y, yaw = xi
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0],
                  [s,  c, 0.0],
                  [0.0, 0.0, 1.0]])  # Rz(yaw), proper rotation by construction
    M = np.eye(4)
    M[:3, :3] = R
    M[0, 3] = x
    M[1, 3] = y
    M[2, 3] = 0.0
    return M


def M44_inverse(M):
    """SE(3) inverse: R^T, -R^T * t.  Avoids numerical drift from np.linalg.inv."""
    R = M[:3, :3]
    t = M[:3, 3]
    M_inv = np.eye(4)
    M_inv[:3, :3] = R.T
    M_inv[:3, 3] = -R.T @ t
    return M_inv


def format_M44(M, label):
    """Print a 4x4 matrix in multi-line YAML format ready for copy-paste."""
    key = label.split(':')[0].strip()
    indent = " " * (len(key) + 5)  # align continuation rows with first value
    print(f"\n# {label}")
    for r in range(4):
        row = ", ".join(f"{M[r, c]: .6f}" for c in range(4))
        if r == 0:
            print(f"  {key}: [ {row},")
        elif r < 3:
            print(f"{indent}{row},")
        else:
            print(f"{indent}{row}]")


def print_pose_info(xi, label):
    """Print the input pose for verification."""
    x, y, yaw = xi
    print(f"  {label}: x={x:.4f}m  y={y:.4f}m  yaw={np.degrees(yaw):.2f}deg ({yaw:.6f}rad)")


# ── Main ──

print("=" * 70)
print("  Pose → 4x4 Homogeneous Matrix Converter")
print("=" * 70)

print("\nInput poses:")
print_pose_info(b_xi_l0, "b_xi_l0")

b_M44_l0 = pose2d_to_M44(b_xi_l0)

# Verify rotation is proper (det=+1, R^T R = I)
R0 = b_M44_l0[:3, :3]
det = np.linalg.det(R0)
orth_err = np.max(np.abs(R0.T @ R0 - np.eye(3)))
print(f"\n  b_M44_l0 rotation check: det={det:.10f}  orthogonality_err={orth_err:.2e}")
assert abs(det - 1.0) < 1e-10, f"Rotation not proper: det={det}"
assert orth_err < 1e-10, f"Rotation not orthogonal: err={orth_err}"

format_M44(b_M44_l0, "b_M44_l0")

if b_xi_l1 is not None:
    print_pose_info(b_xi_l1, "b_xi_l1")

    b_M44_l1 = pose2d_to_M44(b_xi_l1)

    R1 = b_M44_l1[:3, :3]
    det1 = np.linalg.det(R1)
    orth_err1 = np.max(np.abs(R1.T @ R1 - np.eye(3)))
    print(f"\n  b_M44_l1 rotation check: det={det1:.10f}  orthogonality_err={orth_err1:.2e}")
    assert abs(det1 - 1.0) < 1e-10, f"Rotation not proper: det={det1}"
    assert orth_err1 < 1e-10, f"Rotation not orthogonal: err={orth_err1}"

    format_M44(b_M44_l1, "b_M44_l1")

    # l0_M44_l1 = inv(b_M44_l0) @ b_M44_l1
    l0_M44_l1 = M44_inverse(b_M44_l0) @ b_M44_l1

    # Re-normalize rotation block (absorb floating-point drift)
    R_l2l = l0_M44_l1[:3, :3]
    U, _, Vt = np.linalg.svd(R_l2l)
    l0_M44_l1[:3, :3] = U @ Vt  # closest proper rotation

    det_l2l = np.linalg.det(l0_M44_l1[:3, :3])
    print(f"\n  l0_M44_l1 rotation check: det={det_l2l:.10f}")

    format_M44(l0_M44_l1, "l0_M44_l1")

    # Summary: extract angle for quick verification
    theta_l2l = np.arctan2(l0_M44_l1[1, 0], l0_M44_l1[0, 0])
    print(f"\n  l0_M44_l1 summary: tx={l0_M44_l1[0,3]:.4f}m  ty={l0_M44_l1[1,3]:.4f}m  "
          f"theta={np.degrees(theta_l2l):.2f}deg")

print("\n" + "=" * 70)
print("  Done. Copy the lines above into your YAML config.")
print("=" * 70)
