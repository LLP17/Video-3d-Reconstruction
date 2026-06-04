#!/usr/bin/env python3
"""
COLMAP 3D Reconstruction Visualizer
Provides interactive 3D visualization of sparse/dense reconstruction results.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visualizer.sparse_viewer import SparsePCDViewer
from visualizer.dense_viewer import DensePCDViewer
from visualizer.camera_viewer import CameraTrajectoryViewer
from visualizer.web_viewer import launch_web_viewer
from utils.colmap_reader import read_model
from utils.logger import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize COLMAP 3D reconstruction results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-detect and visualize everything
  python scripts/visualize.py --project output/my_scene

  # Sparse point cloud + cameras only
  python scripts/visualize.py --project output/my_scene --mode sparse

  # Dense point cloud
  python scripts/visualize.py --project output/my_scene --mode dense

  # Launch interactive web viewer
  python scripts/visualize.py --project output/my_scene --web

  # Export visualizations as images
  python scripts/visualize.py --project output/my_scene --export
        """,
    )
    parser.add_argument(
        "--project",
        required=True,
        help="Path to the reconstruction output directory",
    )
    parser.add_argument(
        "--mode",
        choices=["sparse", "dense", "mesh", "cameras", "all"],
        default="all",
        help="What to visualize (default: all)",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch interactive web viewer (no GUI required)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for web viewer (default: 8080)",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export visualization screenshots to output directory",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=2.0,
        help="Point size for point cloud rendering (default: 2.0)",
    )
    parser.add_argument(
        "--background",
        choices=["black", "white", "grey"],
        default="black",
        help="Background color (default: black)",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    project_dir = Path(args.project).resolve()
    if not project_dir.exists():
        print(f"[ERROR] Project directory not found: {project_dir}")
        sys.exit(1)

    logger = setup_logger("visualizer", verbose=args.verbose)

    logger.info("=" * 60)
    logger.info("  COLMAP Reconstruction Visualizer")
    logger.info("=" * 60)
    logger.info(f"  Project : {project_dir}")
    logger.info(f"  Mode    : {args.mode}")
    logger.info("=" * 60)

    # Locate reconstruction data
    sparse_txt_dir = project_dir / "sparse" / "0" / "txt"
    sparse_bin_dir = project_dir / "sparse" / "0"
    dense_ply = project_dir / "dense" / "fused.ply"
    mesh_ply = project_dir / "mesh" / "meshed-poisson.ply"

    # Read model
    cameras, images, points3d = None, None, None
    model_dir = sparse_txt_dir if sparse_txt_dir.exists() else sparse_bin_dir
    if model_dir.exists():
        logger.info(f"\nReading COLMAP model from: {model_dir}")
        cameras, images, points3d = read_model(model_dir, logger=logger)
        logger.info(
            f"  Cameras : {len(cameras)}  |  Images : {len(images)}  |  3D points : {len(points3d)}"
        )
    else:
        logger.warning("No sparse model found. Only dense/mesh data will be shown.")

    # ------------------------------------------------------------------
    # Web viewer
    # ------------------------------------------------------------------
    if args.web:
        launch_web_viewer(
            project_dir=project_dir,
            cameras=cameras,
            images=images,
            points3d=points3d,
            dense_ply=dense_ply if dense_ply.exists() else None,
            mesh_ply=mesh_ply if mesh_ply.exists() else None,
            port=args.port,
            logger=logger,
        )
        return

    # ------------------------------------------------------------------
    # Open3D GUI viewers
    # ------------------------------------------------------------------
    try:
        import open3d as o3d
    except ImportError:
        logger.error(
            "open3d is not installed. Install it with:\n"
            "  pip install open3d\n"
            "Or use the web viewer with --web"
        )
        sys.exit(1)

    bg_colors = {"black": [0, 0, 0], "white": [1, 1, 1], "grey": [0.2, 0.2, 0.2]}
    bg = bg_colors[args.background]

    mode = args.mode
    export_dir = project_dir / "visualizations" if args.export else None
    if export_dir:
        export_dir.mkdir(exist_ok=True)

    if mode in ("sparse", "all") and points3d is not None:
        logger.info("\nLaunching sparse point cloud viewer...")
        viewer = SparsePCDViewer(
            points3d=points3d,
            images=images,
            point_size=args.point_size,
            background=bg,
            export_path=export_dir / "sparse.png" if export_dir else None,
        )
        viewer.show()

    if mode in ("cameras", "all") and images is not None:
        logger.info("\nLaunching camera trajectory viewer...")
        viewer = CameraTrajectoryViewer(
            cameras=cameras,
            images=images,
            background=bg,
            export_path=export_dir / "cameras.png" if export_dir else None,
        )
        viewer.show()

    if mode in ("dense", "all") and dense_ply.exists():
        logger.info("\nLaunching dense point cloud viewer...")
        viewer = DensePCDViewer(
            ply_path=dense_ply,
            point_size=args.point_size,
            background=bg,
            export_path=export_dir / "dense.png" if export_dir else None,
        )
        viewer.show()

    if mode in ("mesh", "all") and mesh_ply.exists():
        logger.info("\nLaunching mesh viewer...")
        viewer = DensePCDViewer(
            ply_path=mesh_ply,
            is_mesh=True,
            background=bg,
            export_path=export_dir / "mesh.png" if export_dir else None,
        )
        viewer.show()

    if mode == "all" and not any(
        [
            points3d,
            dense_ply.exists(),
            mesh_ply.exists(),
        ]
    ):
        logger.error(
            "No reconstruction data found in the project directory.\n"
            "Run the pipeline first:\n"
            "  python scripts/run_pipeline.py --video <your_video.mp4>"
        )
        sys.exit(1)

    logger.info("\nVisualization complete.")


if __name__ == "__main__":
    main()
