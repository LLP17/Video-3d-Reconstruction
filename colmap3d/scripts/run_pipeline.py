#!/usr/bin/env python3
"""
COLMAP 3D Reconstruction Pipeline
Converts a video file into a full 3D reconstruction.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.video_extractor import extract_frames
from utils.colmap_runner import ColmapRunner
from utils.logger import setup_logger
from config.settings import PipelineConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description="COLMAP 3D Reconstruction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_pipeline.py --video my_video.mp4
  python scripts/run_pipeline.py --video my_video.mp4 --fps 2 --quality high
  python scripts/run_pipeline.py --video my_video.mp4 --output output/my_scene --skip-dense
        """,
    )
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory (default: output/<video_name>)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=2.0,
        help="Frames per second to extract from video (default: 2.0)",
    )
    parser.add_argument(
        "--quality",
        choices=["low", "medium", "high", "extreme"],
        default="medium",
        help="Reconstruction quality preset (default: medium)",
    )
    parser.add_argument(
        "--skip-dense",
        action="store_true",
        help="Skip dense reconstruction (MVS) — sparse only",
    )
    parser.add_argument(
        "--skip-mesh",
        action="store_true",
        help="Skip mesh generation from dense point cloud",
    )
    parser.add_argument(
        "--camera-model",
        choices=["SIMPLE_RADIAL", "RADIAL", "OPENCV", "FULL_OPENCV"],
        default="OPENCV",
        help="Camera model for feature extraction (default: OPENCV)",
    )
    parser.add_argument(
        "--colmap-path",
        default="colmap",
        help="Path to COLMAP binary (default: colmap, assumes it is in PATH)",
    )
    parser.add_argument(
        "--gpu", action="store_true", default=True, help="Use GPU acceleration (default: True)"
    )
    parser.add_argument("--no-gpu", dest="gpu", action="store_false", help="Disable GPU")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve paths
    video_path = Path(args.video).resolve()
    if not video_path.exists():
        print(f"[ERROR] Video file not found: {video_path}")
        sys.exit(1)

    project_root = Path(__file__).resolve().parent.parent
    output_dir = (
        Path(args.output).resolve()
        if args.output
        else project_root / "output" / video_path.stem
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup logger
    logger = setup_logger(
        "pipeline",
        output_dir / "pipeline.log",
        verbose=args.verbose,
    )

    logger.info("=" * 60)
    logger.info("  COLMAP 3D Reconstruction Pipeline")
    logger.info("=" * 60)
    logger.info(f"  Video    : {video_path}")
    logger.info(f"  Output   : {output_dir}")
    logger.info(f"  FPS      : {args.fps}")
    logger.info(f"  Quality  : {args.quality}")
    logger.info(f"  GPU      : {args.gpu}")
    logger.info("=" * 60)

    start_time = time.time()

    # ------------------------------------------------------------------ #
    # Step 1 – Extract Frames
    # ------------------------------------------------------------------ #
    images_dir = output_dir / "images"
    logger.info("\n[Step 1/4] Extracting frames from video...")
    n_frames = extract_frames(
        video_path=video_path,
        output_dir=images_dir,
        fps=args.fps,
        logger=logger,
    )
    if n_frames == 0:
        logger.error("No frames extracted. Aborting.")
        sys.exit(1)
    logger.info(f"  Extracted {n_frames} frames → {images_dir}")

    # ------------------------------------------------------------------ #
    # Step 2–4 – COLMAP
    # ------------------------------------------------------------------ #
    config = PipelineConfig(
        quality=args.quality,
        camera_model=args.camera_model,
        use_gpu=args.gpu,
    )

    runner = ColmapRunner(
        colmap_binary=args.colmap_path,
        project_dir=output_dir,
        images_dir=images_dir,
        config=config,
        logger=logger,
    )

    logger.info("\n[Step 2/4] Running feature extraction & matching...")
    runner.run_feature_extraction()
    runner.run_feature_matching()

    logger.info("\n[Step 3/4] Running sparse reconstruction (SfM)...")
    runner.run_sparse_reconstruction()
    runner.export_sparse_to_txt()

    if not args.skip_dense:
        logger.info("\n[Step 4/4] Running dense reconstruction (MVS)...")
        runner.run_dense_reconstruction()
        if not args.skip_mesh:
            runner.run_mesh_generation()
    else:
        logger.info("\n[Step 4/4] Skipping dense reconstruction (--skip-dense).")

    elapsed = time.time() - start_time
    logger.info("\n" + "=" * 60)
    logger.info(f"  Pipeline complete in {elapsed:.1f}s")
    logger.info(f"  Results saved to: {output_dir}")
    logger.info("=" * 60)

    # Print quick visualisation hint
    print(f"\n✅  Reconstruction complete!")
    print(f"   Output: {output_dir}")
    print(f"\n   To visualise:")
    print(f"   python scripts/visualize.py --project {output_dir}")


if __name__ == "__main__":
    main()
