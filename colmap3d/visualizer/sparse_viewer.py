"""
Interactive Open3D viewer for the COLMAP sparse point cloud.
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


class SparsePCDViewer:
    """
    Visualises the sparse 3D point cloud recovered by COLMAP SfM.

    Colour information comes directly from the tracked image pixels stored
    in each Point3D.rgb field.
    """

    def __init__(
        self,
        points3d: Dict,
        images: Dict = None,
        point_size: float = 2.0,
        background: List[float] = None,
        export_path: Optional[Path] = None,
    ):
        self.points3d = points3d
        self.images = images
        self.point_size = point_size
        self.background = background or [0.0, 0.0, 0.0]
        self.export_path = export_path

    def _build_point_cloud(self):
        import open3d as o3d

        if not self.points3d:
            return None

        xyz = np.array([p.xyz for p in self.points3d.values()])
        rgb = np.array([p.rgb for p in self.points3d.values()], dtype=np.float64) / 255.0

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        return pcd

    def show(self) -> None:
        import open3d as o3d

        pcd = self._build_point_cloud()
        if pcd is None:
            print("[SparsePCDViewer] No points to display.")
            return

        print(f"  Sparse point cloud: {len(pcd.points):,} points")
        print("  Controls: Left-drag=rotate | Right-drag=pan | Scroll=zoom | Q=quit")

        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="Sparse Point Cloud", width=1280, height=800)
        vis.add_geometry(pcd)

        opt = vis.get_render_option()
        opt.background_color = np.array(self.background)
        opt.point_size = self.point_size

        if self.export_path:
            vis.poll_events()
            vis.update_renderer()
            vis.capture_screen_image(str(self.export_path))
            print(f"  Screenshot saved: {self.export_path}")

        vis.run()
        vis.destroy_window()
