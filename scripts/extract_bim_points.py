#!/usr/bin/env python3
"""
Extract BIM surface points for CGE Option A (warm-start).

Reads OBJ meshes from bim_geometry/ and produces a single bim_points.pt
file containing per-class XYZ point clouds sampled from mesh surfaces.

Output format:  {class_id (int): torch.Tensor [N_c, 3]}

The output is saved to synthetic_data/bim_points.pt so it is automatically
accessible inside the Apptainer container at /opt/Pointcept/data/helios/bim_points.pt
(via the existing bind-mount of synthetic_data → data/helios).

Usage:
    cd NSAI
    python Scripts/extract_bim_points.py

Output:
    synthetic_data/bim_points.pt   (~8 MB)
"""

import random
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BIM_ROOT = Path(__file__).resolve().parent.parent / "bim_geometry"
OUTPUT_PATH = (
    Path(__file__).resolve().parent.parent / "synthetic_data" / "bim_points.pt"
)
FLOORS = ["floor1", "floor2", "floor3", "floor5", "floor7"]
MAX_OBJS_PER_CLASS = 50  # randomly sample up to this many OBJs per class
POINTS_PER_OBJ = 1024  # surface points to sample from each OBJ mesh

# Class name → 0-indexed ID  (alphabetical, matches Helios 13-class scheme)
CLASS_MAP = {
    "Beam": 0,
    "Cable_Tray": 1,
    "Ceiling": 2,
    "Clutter": 3,
    "Column": 4,
    "Door": 5,
    "Drainage_pipe": 6,
    "Duct": 7,
    "Floor": 8,
    "Pipe": 9,
    "Sprinkler": 10,
    "Wall": 11,
    "Window": 12,
}


# ---------------------------------------------------------------------------
# OBJ parsing & surface sampling
# ---------------------------------------------------------------------------


def parse_obj(obj_path):
    """Parse vertices and triangle faces from a Wavefront OBJ file."""
    vertices = []
    faces = []
    with open(obj_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "v" and len(parts) >= 4:
                vertices.append(
                    [float(parts[1]), float(parts[2]), float(parts[3])]
                )
            elif parts[0] == "f":
                # Handle v, v/vt, v/vt/vn, v//vn formats
                idxs = []
                for p in parts[1:]:
                    idxs.append(int(p.split("/")[0]) - 1)  # 0-indexed
                # Triangulate n-gons via fan
                for i in range(1, len(idxs) - 1):
                    faces.append([idxs[0], idxs[i], idxs[i + 1]])
    return np.array(vertices, dtype=np.float32), faces


def sample_surface(vertices, faces, num_points):
    """Sample points uniformly from mesh surface using face-area weighting.

    Falls back to vertex sampling if the mesh has no faces or is degenerate.
    """
    if len(faces) == 0 or len(vertices) < 3:
        if len(vertices) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        idx = np.random.choice(
            len(vertices),
            min(num_points, len(vertices)),
            replace=len(vertices) < num_points,
        )
        return vertices[idx]

    triangles = vertices[np.array(faces)]  # [F, 3, 3]
    v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = areas.sum()

    if total_area < 1e-10:
        # Degenerate mesh — fall back to vertices
        idx = np.random.choice(
            len(vertices), min(num_points, len(vertices)), replace=True
        )
        return vertices[idx]

    # Sample triangles proportional to area
    probs = areas / total_area
    chosen = np.random.choice(len(faces), num_points, p=probs, replace=True)

    # Random barycentric coordinates
    r1 = np.sqrt(np.random.rand(num_points, 1).astype(np.float32))
    r2 = np.random.rand(num_points, 1).astype(np.float32)
    tri = triangles[chosen]
    points = (
        (1 - r1) * tri[:, 0]
        + r1 * (1 - r2) * tri[:, 1]
        + r1 * r2 * tri[:, 2]
    )
    return points


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    random.seed(42)
    np.random.seed(42)

    print("=" * 60)
    print("BIM Point Extraction for CGE Option A")
    print("=" * 60)
    print(f"BIM root:    {BIM_ROOT}")
    print(f"Output:      {OUTPUT_PATH}")
    print(f"Floors:      {FLOORS}")
    print(f"Max OBJs:    {MAX_OBJS_PER_CLASS} per class")
    print(f"Points/OBJ:  {POINTS_PER_OBJ}")
    print()

    all_points = {}

    for class_name, class_id in sorted(CLASS_MAP.items(), key=lambda x: x[1]):
        # Collect all OBJ files across floors
        obj_files = []
        for floor in FLOORS:
            class_dir = BIM_ROOT / floor / class_name
            if class_dir.exists():
                obj_files.extend(list(class_dir.glob("*.obj")))

        if not obj_files:
            print(
                f"  [{class_id:2d}] {class_name:<15s}: NO OBJ files — skipping"
            )
            continue

        # Sample up to MAX_OBJS_PER_CLASS (use all if fewer)
        if len(obj_files) > MAX_OBJS_PER_CLASS:
            sampled = random.sample(obj_files, MAX_OBJS_PER_CLASS)
        else:
            sampled = obj_files

        class_points = []
        n_empty = 0
        for obj_path in sampled:
            vertices, faces = parse_obj(obj_path)
            if len(vertices) == 0:
                n_empty += 1
                continue
            pts = sample_surface(vertices, faces, POINTS_PER_OBJ)
            class_points.append(pts)

        if class_points:
            class_points = np.concatenate(class_points, axis=0)
            all_points[class_id] = torch.from_numpy(class_points)
            print(
                f"  [{class_id:2d}] {class_name:<15s}: "
                f"{len(sampled):4d} OBJs ({n_empty} empty) → "
                f"{class_points.shape[0]:6d} points"
            )
        else:
            print(
                f"  [{class_id:2d}] {class_name:<15s}: "
                f"all OBJs empty — skipping"
            )

    # Save
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(all_points, OUTPUT_PATH)
    total_pts = sum(v.shape[0] for v in all_points.values())
    size_mb = OUTPUT_PATH.stat().st_size / 1024 / 1024
    print(f"\n{'=' * 60}")
    print(f"Saved {len(all_points)} classes to {OUTPUT_PATH}")
    print(f"Total points: {total_pts:,}  |  File size: {size_mb:.1f} MB")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
