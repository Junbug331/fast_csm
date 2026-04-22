#!/usr/bin/env python3
"""
pointcloud_viewer.py — matplotlib viewer for PCD / PLY files.

Shows a top-down XY scatter of the pointcloud with an origin axis
cross drawn over it:
  X = red, Y = green.
Z is encoded as point color (viridis) so elevation is still visible.
Use --3d to get a full 3D scatter with X/Y/Z arrows at origin instead.

Open3D is used only as the file loader (handles PCD + PLY, both
ASCII and binary). All rendering is pure matplotlib.

Usage:
  python3 tools/pointcloud_viewer.py maps/demo_map.pcd
  python3 tools/pointcloud_viewer.py some_scan.ply --axis-size 0.5
  python3 tools/pointcloud_viewer.py cloud.pcd --3d --point-size 2

Headless-safe: if --save is passed or no DISPLAY is set, the figure
is written to a PNG (default tmp/pointcloud_viewer.png) instead of
popping a window.

Deps: open3d, numpy, matplotlib.
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
# matplotlib.pyplot is imported lazily inside main() so the backend
# can be switched to 'Agg' before the GUI toolkit is pulled in.


def load_cloud(path):
    """Return (points Nx3 float64, colors Nx3 or None) from PCD/PLY via Open3D."""
    try:
        import open3d as o3d
    except ImportError:
        sys.exit(
            "Missing dependency: open3d.\n"
            "Install with: pip install open3d --break-system-packages"
        )
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points, dtype=np.float64)
    colors = np.asarray(pcd.colors, dtype=np.float64) if pcd.has_colors() else None
    return pts, colors


def draw_origin_axes_2d(ax, length):
    """Red +X and green +Y arrows from origin (top-down view)."""
    ax.arrow(0, 0, length, 0,
             color='red',   head_width=length * 0.08,
             length_includes_head=True, zorder=10, linewidth=1.5)
    ax.arrow(0, 0, 0, length,
             color='green', head_width=length * 0.08,
             length_includes_head=True, zorder=10, linewidth=1.5)
    ax.plot([0], [0], 'ko', markersize=4, zorder=11)
    ax.text(length * 1.05, 0, 'X', color='red',   fontsize=10, va='center')
    ax.text(0, length * 1.05, 'Y', color='green', fontsize=10, ha='center')


def draw_origin_axes_3d(ax, length):
    """Red +X, green +Y, blue +Z arrows at the origin (3D view)."""
    kw = dict(arrow_length_ratio=0.08, linewidth=2, zorder=10)
    ax.quiver(0, 0, 0, length, 0, 0, color='red',   **kw)
    ax.quiver(0, 0, 0, 0, length, 0, color='green', **kw)
    ax.quiver(0, 0, 0, 0, 0, length, color='blue',  **kw)
    ax.text(length * 1.1, 0, 0, 'X', color='red')
    ax.text(0, length * 1.1, 0, 'Y', color='green')
    ax.text(0, 0, length * 1.1, 'Z', color='blue')


def main():
    parser = argparse.ArgumentParser(
        description="Matplotlib viewer for PCD / PLY pointclouds.")
    parser.add_argument('path', help='Path to the .pcd or .ply file')
    parser.add_argument(
        '--3d', dest='three_d', action='store_true',
        help='3D scatter with X/Y/Z arrows at origin (default is top-down XY).')
    parser.add_argument(
        '--axis-size', type=float, default=None,
        help='Origin axis length in meters (default: 10%% of cloud span).')
    parser.add_argument(
        '--point-size', type=float, default=0.5,
        help='Scatter point size (default: 0.5).')
    parser.add_argument(
        '--subsample', type=int, default=500000,
        help='Max points to plot; random-downsample if cloud is larger. '
             'Default: 500000. Pass 0 to disable.')
    parser.add_argument(
        '--color', default='height',
        choices=('height', 'mono', 'file'),
        help='height = viridis by z (default), mono = grey, '
             'file = use cloud colors if present (falls back to grey).')
    parser.add_argument(
        '--save', default=None,
        help='Save PNG instead of showing. Auto-defaults to '
             'tmp/pointcloud_viewer.png when no DISPLAY is available.')
    args = parser.parse_args()

    if not os.path.isfile(args.path):
        sys.exit("File not found: {}".format(args.path))
    ext = os.path.splitext(args.path)[1].lower()
    if ext not in ('.pcd', '.ply'):
        sys.exit("Unsupported extension {} (expected .pcd or .ply)".format(ext))

    # Pick matplotlib backend BEFORE importing pyplot so a GUI toolkit
    # isn't pulled in when running headless (e.g. inside Docker).
    save_path = args.save
    headless = (save_path is not None) or (not os.environ.get('DISPLAY'))
    if headless:
        matplotlib.use('Agg')
        if save_path is None:
            save_path = 'tmp/pointcloud_viewer.png'
    import matplotlib.pyplot as plt

    print("Loading: {}".format(args.path))
    pts, cloud_colors = load_cloud(args.path)
    n = len(pts)
    if n == 0:
        sys.exit("Empty pointcloud: {}".format(args.path))
    print("  {} points".format(n))

    if args.subsample > 0 and n > args.subsample:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, args.subsample, replace=False)
        pts = pts[idx]
        if cloud_colors is not None:
            cloud_colors = cloud_colors[idx]
        print("  subsampled to {} for plotting".format(args.subsample))

    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    span = float(max(mx - mn))
    axis_len = args.axis_size if args.axis_size is not None else max(span * 0.1, 0.5)
    print("Bounds: x=[{:.3f}, {:.3f}]  y=[{:.3f}, {:.3f}]  z=[{:.3f}, {:.3f}]".format(
        mn[0], mx[0], mn[1], mx[1], mn[2], mx[2]))
    print("Axis length: {:.3f} m".format(axis_len))

    if args.color == 'height':
        c = pts[:, 2]; cmap = 'viridis'
    elif args.color == 'mono':
        c = 'dimgrey'; cmap = None
    else:  # file
        c = cloud_colors if cloud_colors is not None else 'dimgrey'
        cmap = None

    if args.three_d:
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers '3d')
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   c=c, cmap=cmap, s=args.point_size)
        draw_origin_axes_3d(ax, axis_len)
        # Equal aspect — matplotlib 3D requires a manual box.
        extent = max(float(mx[0] - mn[0]),
                     float(mx[1] - mn[1]),
                     float(mx[2] - mn[2]), 2.0)
        cx, cy, cz = (mn + mx) / 2.0
        half = extent / 2.0
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_zlim(cz - half, cz + half)
        try:
            ax.set_box_aspect([1, 1, 1])
        except AttributeError:
            pass  # matplotlib < 3.3
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_zlabel('z (m)')
    else:
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.scatter(pts[:, 0], pts[:, 1],
                   c=c, cmap=cmap, s=args.point_size)
        draw_origin_axes_2d(ax, axis_len)
        ax.axhline(0, color='black', linewidth=0.3, alpha=0.5)
        ax.axvline(0, color='black', linewidth=0.3, alpha=0.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')

    fig.suptitle('{}   ({} pts{})'.format(
        os.path.basename(args.path), n,
        ' shown' if args.subsample and n > args.subsample else ''))
    fig.tight_layout()

    if save_path:
        out_dir = os.path.dirname(save_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print("Saved: {}".format(save_path))
    else:
        plt.show()


if __name__ == '__main__':
    main()
