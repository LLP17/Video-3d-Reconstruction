"""
Open3D viewer for the COLMAP dense point cloud (fused.ply) or mesh.
"""

from pathlib import Path
from typing import List, Optional


class DensePCDViewer:
    """
    Loads and displays a PLY file as either a point cloud or a triangle mesh.
    """

    def __init__(
        self,
        ply_path: Path,
        is_mesh: bool = False,
        point_size: float = 1.5,
        background: List[float] = None,
        export_path: Optional[Path] = None,
    ):
        self.ply_path = Path(ply_path)
        self.is_mesh = is_mesh
        self.point_size = point_size
        self.background = background or [0.0, 0.0, 0.0]
        self.export_path = export_path

    def show(self) -> None:
        import open3d as o3d
        import numpy as np

        if not self.ply_path.exists():
            print(f"[DensePCDViewer] File not found: {self.ply_path}")
            return

        if self.is_mesh:
            geom = o3d.io.read_triangle_mesh(str(self.ply_path))
            geom.compute_vertex_normals()
            label = f"Mesh — {len(geom.triangles):,} triangles"
        else:
            geom = o3d.io.read_point_cloud(str(self.ply_path))
            label = f"Dense Point Cloud — {len(geom.points):,} points"

        print(f"  {label}")
        print("  Controls: Left-drag=rotate | Right-drag=pan | Scroll=zoom | Q=quit")

        vis = o3d.visualization.Visualizer()
        title = "Mesh Viewer" if self.is_mesh else "Dense Point Cloud"
        vis.create_window(window_name=title, width=1280, height=800)
        vis.add_geometry(geom)

        opt = vis.get_render_option()
        opt.background_color = np.array(self.background)
        if not self.is_mesh:
            opt.point_size = self.point_size

        if self.export_path:
            vis.poll_events()
            vis.update_renderer()
            vis.capture_screen_image(str(self.export_path))
            print(f"  Screenshot saved: {self.export_path}")

        vis.run()
        vis.destroy_window()
