"""
Visualises camera poses recovered by COLMAP SfM as frustums + trajectory.
"""

from typing import Dict, List, Optional
from pathlib import Path

import numpy as np


def _create_camera_frustum(R: np.ndarray, t: np.ndarray, scale: float = 0.1):
    """Return Open3D line set representing a camera frustum."""
    import open3d as o3d

    # Frustum corners in camera space (simple pyramid)
    pts_cam = np.array([
        [0, 0, 0],        # apex (optical centre)
        [ scale,  scale, scale * 2],
        [-scale,  scale, scale * 2],
        [-scale, -scale, scale * 2],
        [ scale, -scale, scale * 2],
    ])

    # Transform to world space: X_w = R^T (X_c - t)
    center = -R.T @ t
    pts_world = (R.T @ (pts_cam - t).T).T

    # Override apex with actual camera center
    pts_world[0] = center

    lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(pts_world),
        lines=o3d.utility.Vector2iVector(lines),
    )
    ls.paint_uniform_color([0.0, 0.8, 0.2])
    return ls, center


class CameraTrajectoryViewer:
    """
    Displays all recovered camera poses as green frustums connected by a
    trajectory line, alongside the sparse point cloud if provided.
    """

    def __init__(
        self,
        cameras: Dict,
        images: Dict,
        points3d: Dict = None,
        frustum_scale: float = 0.1,
        background: List[float] = None,
        export_path: Optional[Path] = None,
    ):
        self.cameras = cameras
        self.images = images
        self.points3d = points3d
        self.frustum_scale = frustum_scale
        self.background = background or [0.0, 0.0, 0.0]
        self.export_path = export_path

    def show(self) -> None:
        import open3d as o3d

        from utils.colmap_reader import qvec_to_rotation_matrix

        geometries = []
        centers = []

        for img in self.images.values():
            R = qvec_to_rotation_matrix(img.qvec)
            frustum, center = _create_camera_frustum(R, img.tvec, self.frustum_scale)
            geometries.append(frustum)
            centers.append(center)

        # Trajectory line connecting camera centres in image-name order
        if len(centers) >= 2:
            sorted_images = sorted(self.images.values(), key=lambda i: i.name)
            ordered_centers = []
            for img in sorted_images:
                R = qvec_to_rotation_matrix(img.qvec)
                ordered_centers.append(-R.T @ img.tvec)

            traj = o3d.geometry.LineSet(
                points=o3d.utility.Vector3dVector(ordered_centers),
                lines=o3d.utility.Vector2iVector(
                    [[j, j + 1] for j in range(len(ordered_centers) - 1)]
                ),
            )
            traj.paint_uniform_color([1.0, 0.5, 0.0])
            geometries.append(traj)

        # Optional sparse point cloud
        if self.points3d:
            xyz = np.array([p.xyz for p in self.points3d.values()])
            rgb = np.array([p.rgb for p in self.points3d.values()], dtype=np.float64) / 255.0
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz)
            pcd.colors = o3d.utility.Vector3dVector(rgb)
            geometries.append(pcd)

        print(f"  Camera trajectory: {len(self.images)} cameras")
        print("  Green = frustums  |  Orange = trajectory")
        print("  Controls: Left-drag=rotate | Right-drag=pan | Scroll=zoom | Q=quit")

        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="Camera Trajectory", width=1280, height=800)
        for g in geometries:
            vis.add_geometry(g)

        opt = vis.get_render_option()
        opt.background_color = np.array(self.background)
        opt.point_size = 1.5
        opt.line_width = 2.0

        if self.export_path:
            vis.poll_events()
            vis.update_renderer()
            vis.capture_screen_image(str(self.export_path))
            print(f"  Screenshot saved: {self.export_path}")

        vis.run()
        vis.destroy_window()
