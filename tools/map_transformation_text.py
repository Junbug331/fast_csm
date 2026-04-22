#!/usr/bin/env python3
"""
map_transformation_text.py — visualize a saved FMS Map Transform.

Loads:
  maps/demo_map.pcd                              (original pointcloud, w0)
  fms_map_transforms/demo_fms_transform.yaml     (new_T_old)

Renders the original pointcloud and the transformed pointcloud
(new_T_old * old_pointcloud) side-by-side in a single matplotlib
window. Each subplot has its own origin axes drawn (X=red, Y=green)
so the target region of the transform can be inspected at a glance.

Usage:
  python3 tools/map_transformation_text.py
  python3 tools/map_transformation_text.py --pcd maps/foo.pcd \\
                                           --yaml fms_map_transforms/bar.yaml

Dependencies: numpy, PyYAML, matplotlib.
"""

import argparse
import os
import sys

import numpy as np
import yaml
import matplotlib
# Note: matplotlib.pyplot is imported lazily inside main() so the
# backend can be switched to 'Agg' before pyplot pulls in a GUI
# toolkit — required when running headless (e.g. inside Docker with
# no DISPLAY).


def load_pcd_xyz(path):
    """Load xyz points from a PCD file.

    Supports ASCII and binary_little_endian with 'F' (float) fields.
    Only x/y/z columns are extracted (extra fields are ignored). This
    matches what Open3D's WritePointCloud produces for a 3-field cloud
    — the same writer used by slam_web_live's Map Build pipeline.
    """
    with open(path, 'rb') as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("PCD truncated before DATA: {}".format(path))
            ln = line.decode('ascii', errors='replace').strip()
            header.append(ln)
            if ln.startswith('DATA '):
                break
        fields = sizes = types = None
        n = None
        data_type = None
        for ln in header:
            if ln.startswith('FIELDS'):
                fields = ln.split()[1:]
            elif ln.startswith('SIZE'):
                sizes = [int(s) for s in ln.split()[1:]]
            elif ln.startswith('TYPE'):
                types = ln.split()[1:]
            elif ln.startswith('POINTS'):
                n = int(ln.split()[1])
            elif ln.startswith('DATA'):
                data_type = ln.split()[1].strip()
        if None in (fields, sizes, types, n, data_type):
            raise ValueError("PCD header missing FIELDS/SIZE/TYPE/POINTS/DATA")
        try:
            ix = fields.index('x')
            iy = fields.index('y')
            iz = fields.index('z')
        except ValueError:
            raise ValueError("PCD lacks x/y/z fields: {}".format(fields))

        if data_type == 'ascii':
            pts = np.zeros((n, 3), dtype=np.float64)
            for i in range(n):
                line = f.readline().decode('ascii').strip()
                if not line:
                    break
                vals = line.split()
                pts[i, 0] = float(vals[ix])
                pts[i, 1] = float(vals[iy])
                pts[i, 2] = float(vals[iz])
            return pts

        if data_type not in ('binary', 'binary_little_endian'):
            raise ValueError("unsupported PCD DATA type: {}".format(data_type))

        row_size = sum(sizes)
        raw = f.read(n * row_size)
        if len(raw) != n * row_size:
            raise ValueError(
                "PCD binary body short: got {} bytes, expected {}".format(
                    len(raw), n * row_size))
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(n, row_size)

        offsets = [0]
        for s in sizes[:-1]:
            offsets.append(offsets[-1] + s)

        def extract(col):
            off = offsets[col]
            sz = sizes[col]
            tp = types[col]
            slab = arr[:, off:off + sz].tobytes()
            if tp == 'F' and sz == 4:
                return np.frombuffer(slab, dtype=np.float32).astype(np.float64)
            if tp == 'F' and sz == 8:
                return np.frombuffer(slab, dtype=np.float64)
            raise ValueError(
                "unsupported PCD field type/size col={} {}/{}".format(
                    col, tp, sz))

        return np.stack([extract(ix), extract(iy), extract(iz)], axis=1)


def load_transform(path):
    """Load a 4x4 new_T_old matrix from the FMS Map Transform YAML.

    Expects a top-level 'new_T_old' key carrying a flat 16-element
    row-major sequence (matches the writer in
    web/src/slam_web_server.cpp::/api/fms-map-transform/save).
    """
    with open(path, 'r') as f:
        data = yaml.safe_load(f)
    if 'new_T_old' not in data:
        raise ValueError("'new_T_old' key missing in {}".format(path))
    flat = data['new_T_old']
    if len(flat) != 16:
        raise ValueError(
            "'new_T_old' must have 16 elements, got {} ({})".format(
                len(flat), path))
    return np.asarray(flat, dtype=np.float64).reshape(4, 4)


def apply_transform(pts_xyz, T):
    """Apply a 4x4 homogeneous transform to an (N, 3) point array."""
    n = pts_xyz.shape[0]
    hg = np.hstack([pts_xyz, np.ones((n, 1), dtype=pts_xyz.dtype)])
    return (T @ hg.T).T[:, :3]


def draw_origin_axes(ax, length):
    """Draw world-frame origin: +X red, +Y green, origin dot."""
    ax.arrow(0, 0, length, 0,
             color='red', head_width=length * 0.08,
             length_includes_head=True, zorder=10, linewidth=1.5)
    ax.arrow(0, 0, 0, length,
             color='green', head_width=length * 0.08,
             length_includes_head=True, zorder=10, linewidth=1.5)
    ax.plot([0], [0], 'ko', markersize=4, zorder=11)
    ax.text(length * 1.05, 0, 'X', color='red',
            fontsize=10, va='center')
    ax.text(0, length * 1.05, 'Y', color='green',
            fontsize=10, ha='center')


def main():
    parser = argparse.ArgumentParser(
        description="Visualize an FMS Map Transform against a PCD.")
    parser.add_argument(
        '--pcd', default='maps/demo_map.pcd',
        help='Path to the input PCD file (default: maps/demo_map.pcd)')
    parser.add_argument(
        '--yaml', default='fms_map_transforms/demo_fms_transform.yaml',
        help='Path to the FMS Map Transform YAML '
             '(default: fms_map_transforms/demo_fms_transform.yaml)')
    parser.add_argument(
        '--save', default=None,
        help='Save the figure to this path instead of showing. '
             'When no DISPLAY is available (e.g. inside a Docker '
             'container), this is auto-set to '
             'tmp/map_transform_test.png.')
    args = parser.parse_args()

    # Pick the matplotlib backend BEFORE importing pyplot. Headless
    # is the default inside Docker (no DISPLAY) or whenever the user
    # asked for a file via --save.
    save_path = args.save
    headless = (save_path is not None) or (not os.environ.get('DISPLAY'))
    if headless:
        matplotlib.use('Agg')
        if save_path is None:
            save_path = 'tmp/map_transform_test.png'
    import matplotlib.pyplot as plt

    if not os.path.isfile(args.pcd):
        sys.exit("PCD not found: {}".format(args.pcd))
    if not os.path.isfile(args.yaml):
        sys.exit("YAML not found: {}".format(args.yaml))

    print("Loading PCD:  {}".format(args.pcd))
    pts = load_pcd_xyz(args.pcd)
    print("  {} points".format(len(pts)))

    print("Loading YAML: {}".format(args.yaml))
    T = load_transform(args.yaml)
    print("new_T_old =")
    print(T)

    tpts = apply_transform(pts, T)

    # Arrow length common to both subplots so they look comparable.
    ext = np.concatenate([pts[:, :2], tpts[:, :2]], axis=0)
    # Use np.ptp(...) rather than the ndarray method — the latter was
    # removed in NumPy 2.0, which open3d pulls in as a transitive dep.
    span = max(np.ptp(ext[:, 0]), np.ptp(ext[:, 1]), 2.0)
    arrow_len = max(span * 0.05, 0.5)

    dyaw_deg = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

    ax1.scatter(pts[:, 0], pts[:, 1], s=0.5, c='gray')
    ax1.set_title('Original   ({})'.format(args.pcd))
    ax1.set_xlabel('x (m)')
    ax1.set_ylabel('y (m)')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(0, color='black', linewidth=0.3, alpha=0.5)
    ax1.axvline(0, color='black', linewidth=0.3, alpha=0.5)
    draw_origin_axes(ax1, arrow_len)

    ax2.scatter(tpts[:, 0], tpts[:, 1], s=0.5, c='darkorange')
    ax2.set_title('Transformed   new_T_old   ({})'.format(args.yaml))
    ax2.set_xlabel('x (m)')
    ax2.set_ylabel('y (m)')
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(0, color='black', linewidth=0.3, alpha=0.5)
    ax2.axvline(0, color='black', linewidth=0.3, alpha=0.5)
    draw_origin_axes(ax2, arrow_len)

    fig.suptitle(
        "FMS Map Transform Test     "
        "dx={:.3f}m   dy={:.3f}m   dyaw={:.2f} deg".format(
            T[0, 3], T[1, 3], dyaw_deg),
        fontsize=12)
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
