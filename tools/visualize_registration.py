#!/usr/bin/env python3
"""
visualize_registration.py — overlay the reference map and the registered
b-map in a single matplotlib figure so you can eyeball how well fast_csm
aligned them.

Shows a top-down XY scatter with the two clouds in different colors and a
legend.  Good registration ⇒ the colors blend; bad registration ⇒ you see
two clearly offset wall outlines.

Usage:
  python3 tools/visualize_registration.py
  python3 tools/visualize_registration.py \\
      --map pcd_files/w_map.pcd \\
      --registered pcd_files/b_map_registered.pcd

Headless-safe: if --save is passed or no DISPLAY is set, writes a PNG
instead of opening a window (default tools/tmp_data/visualize_registration.png).

Deps: open3d (loader), numpy, matplotlib.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
# matplotlib.pyplot is imported lazily so we can switch to Agg before
# the GUI toolkit is pulled in.


def load_xy(path):
    """Return an (N, 2) numpy array of (x, y) from a PCD/PLY via Open3D."""
    try:
        import open3d as o3d
    except ImportError as e:
        sys.exit(
            "open3d is required for PCD loading.  Install with "
            "`pip install open3d`.\n"
            f"  (import error: {e})"
        )
    cloud = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(cloud.points)
    if pts.size == 0:
        sys.exit(f"{path}: no points loaded (empty or unreadable PCD)")
    return pts[:, :2]


def main():
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map",
                        default=str(default_root / "pcd_files/w_map.pcd"),
                        help="Reference map PCD (default: pcd_files/w_map.pcd)")
    parser.add_argument("--registered",
                        default=str(default_root /
                                    "pcd_files/b_map_registered.pcd"),
                        help="Registered cloud PCD "
                             "(default: pcd_files/b_map_registered.pcd)")
    parser.add_argument("--map-color", default="tab:blue")
    parser.add_argument("--registered-color", default="tab:red")
    parser.add_argument("--point-size", type=float, default=0.6,
                        help="Marker size (default: 0.6)")
    parser.add_argument("--alpha", type=float, default=0.6,
                        help="Point alpha (default: 0.6)")
    parser.add_argument("--save", default=None,
                        help="Save figure to this path instead of showing.")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()

    headless = bool(args.save) or not os.environ.get("DISPLAY")
    if headless:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    map_xy = load_xy(args.map)
    reg_xy = load_xy(args.registered)

    print(f"Loaded {len(map_xy):>6} points from {args.map}")
    print(f"Loaded {len(reg_xy):>6} points from {args.registered}")

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(map_xy[:, 0], map_xy[:, 1],
               s=args.point_size, c=args.map_color,
               alpha=args.alpha,
               label=f"w_map  ({len(map_xy)} pts)",
               edgecolors="none")
    ax.scatter(reg_xy[:, 0], reg_xy[:, 1],
               s=args.point_size, c=args.registered_color,
               alpha=args.alpha,
               label=f"b_map_registered  ({len(reg_xy)} pts)",
               edgecolors="none")

    # Bounding boxes so it's obvious if the clouds share a frame.
    bbox_lines = [
        f"w_map  x in [{map_xy[:,0].min():+.2f}, {map_xy[:,0].max():+.2f}]  "
        f"y in [{map_xy[:,1].min():+.2f}, {map_xy[:,1].max():+.2f}]",
        f"reg    x in [{reg_xy[:,0].min():+.2f}, {reg_xy[:,0].max():+.2f}]  "
        f"y in [{reg_xy[:,1].min():+.2f}, {reg_xy[:,1].max():+.2f}]",
    ]
    ax.text(0.01, 0.99, "\n".join(bbox_lines),
            transform=ax.transAxes, ha="left", va="top", fontsize=8,
            family="monospace",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="lightgray"))

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle=":", alpha=0.4)
    leg = ax.legend(loc="upper right", markerscale=5, framealpha=0.9)
    leg.set_title("Point cloud")
    ax.set_title("fast_csm registration overlay")
    fig.tight_layout()

    if headless:
        save_path = args.save or str(
            default_root / "tools/tmp_data/visualize_registration.png")
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=args.dpi)
        print(f"Saved figure to {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
