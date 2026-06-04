"""
Wraps COLMAP CLI commands for the full reconstruction pipeline.
"""

import logging
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any, Optional

from config.settings import PipelineConfig


class ColmapRunner:
    """
    Orchestrates all COLMAP CLI calls for a reconstruction project.

    Directory layout created inside ``project_dir``:
        images/          ← extracted frames (provided externally)
        database.db      ← COLMAP feature database
        sparse/0/        ← SfM sparse model (binary)
        sparse/0/txt/    ← same model exported as text
        dense/           ← undistorted images + depth maps + fused.ply
        mesh/            ← Poisson / Delaunay mesh output
    """

    def __init__(
        self,
        colmap_binary: str,
        project_dir: Path,
        images_dir: Path,
        config: PipelineConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.colmap = colmap_binary
        self.project_dir = Path(project_dir)
        self.images_dir = Path(images_dir)
        self.config = config
        self.log = logger or logging.getLogger(__name__)

        # Canonical sub-directories
        self.db_path = self.project_dir / "database.db"
        self.sparse_dir = self.project_dir / "sparse"
        self.sparse_model_dir = self.sparse_dir / "0"
        self.sparse_txt_dir = self.sparse_model_dir / "txt"
        self.dense_dir = self.project_dir / "dense"
        self.mesh_dir = self.project_dir / "mesh"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run(self, cmd: list, step_name: str) -> None:
        """Execute a COLMAP command, streaming output to the logger."""
        self.log.info(f"  Running: {' '.join(str(c) for c in cmd)}")
        try:
            process = subprocess.Popen(
                [str(c) for c in cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for line in process.stdout:
                line = line.rstrip()
                if line:
                    self.log.debug(f"  [colmap] {line}")
            process.wait()
            if process.returncode != 0:
                self.log.error(f"  COLMAP step '{step_name}' failed (exit {process.returncode}).")
                sys.exit(process.returncode)
        except FileNotFoundError:
            self.log.error(
                f"  COLMAP binary not found: '{self.colmap}'\n"
                "  Install COLMAP and ensure it is on your PATH, or pass --colmap-path."
            )
            sys.exit(1)

    @staticmethod
    def _params_to_args(params: Dict[str, Any]) -> list:
        """Convert a dict of COLMAP params to a flat CLI argument list."""
        args = []
        for key, value in params.items():
            args.extend([f"--{key}", str(value)])
        return args

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    def run_feature_extraction(self) -> None:
        """SIFT feature extraction into the COLMAP database."""
        self.project_dir.mkdir(parents=True, exist_ok=True)
        params = self.config.get_sift_params()
        cmd = (
            [self.colmap, "feature_extractor",
             "--database_path", self.db_path,
             "--image_path", self.images_dir]
            + self._params_to_args(params)
        )
        self._run(cmd, "feature_extractor")

    def run_feature_matching(self) -> None:
        """Match extracted features across image pairs."""
        method = self.config.matching_method
        params = self.config.get_matching_params()

        if method == "sequential":
            matcher = "sequential_matcher"
        elif method == "vocab_tree":
            if not self.config.vocab_tree_path:
                self.log.error("vocab_tree matching requires --vocab-tree-path.")
                sys.exit(1)
            matcher = "vocab_tree_matcher"
            params["VocabTreeMatching.vocab_tree_path"] = self.config.vocab_tree_path
        else:
            matcher = "exhaustive_matcher"

        cmd = (
            [self.colmap, matcher, "--database_path", self.db_path]
            + self._params_to_args(params)
        )
        self._run(cmd, matcher)

    def run_sparse_reconstruction(self) -> None:
        """Incremental SfM — produces a sparse point cloud and camera poses."""
        self.sparse_dir.mkdir(parents=True, exist_ok=True)
        params = self.config.get_mapper_params()
        cmd = (
            [self.colmap, "mapper",
             "--database_path", self.db_path,
             "--image_path", self.images_dir,
             "--output_path", self.sparse_dir]
            + self._params_to_args(params)
        )
        self._run(cmd, "mapper")

    def export_sparse_to_txt(self) -> None:
        """Export the binary sparse model to human-readable TXT format."""
        if not self.sparse_model_dir.exists():
            self.log.warning("Sparse model directory not found; skipping TXT export.")
            return
        self.sparse_txt_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.colmap, "model_converter",
            "--input_path", self.sparse_model_dir,
            "--output_path", self.sparse_txt_dir,
            "--output_type", "TXT",
        ]
        self._run(cmd, "model_converter (→TXT)")

    def run_dense_reconstruction(self) -> None:
        """
        Dense multi-view stereo reconstruction:
          1. image_undistorter   – rectify images using recovered intrinsics
          2. patch_match_stereo  – compute per-image depth + normal maps
          3. stereo_fusion       – fuse depth maps into fused.ply
        """
        self.dense_dir.mkdir(parents=True, exist_ok=True)
        params = self.config.get_dense_params()

        # Step A – undistort
        self._run([
            self.colmap, "image_undistorter",
            "--image_path", self.images_dir,
            "--input_path", self.sparse_model_dir,
            "--output_path", self.dense_dir,
            "--output_type", "COLMAP",
        ], "image_undistorter")

        # Step B – patch match stereo
        dense_params = {k: v for k, v in params.items() if k.startswith("PatchMatch")}
        self._run(
            [self.colmap, "patch_match_stereo",
             "--workspace_path", self.dense_dir,
             "--workspace_format", "COLMAP",
             "--PatchMatchStereo.geom_consistency", "true"]
            + self._params_to_args(dense_params),
            "patch_match_stereo",
        )

        # Step C – stereo fusion
        fusion_params = {k: v for k, v in params.items() if k.startswith("StereoFusion")}
        self._run(
            [self.colmap, "stereo_fusion",
             "--workspace_path", self.dense_dir,
             "--workspace_format", "COLMAP",
             "--input_type", "geometric",
             "--output_path", self.dense_dir / "fused.ply"]
            + self._params_to_args(fusion_params),
            "stereo_fusion",
        )

    def run_mesh_generation(self) -> None:
        """Generate a surface mesh from the fused dense point cloud."""
        fused_ply = self.dense_dir / "fused.ply"
        if not fused_ply.exists():
            self.log.warning("fused.ply not found; skipping mesh generation.")
            return

        self.mesh_dir.mkdir(parents=True, exist_ok=True)
        method = self.config.mesh_method

        if method == "delaunay":
            cmd = [
                self.colmap, "delaunay_mesher",
                "--input_path", self.dense_dir,
                "--output_path", self.mesh_dir / "meshed-delaunay.ply",
            ]
            step = "delaunay_mesher"
        else:
            cmd = [
                self.colmap, "poisson_mesher",
                "--input_path", fused_ply,
                "--output_path", self.mesh_dir / "meshed-poisson.ply",
            ]
            step = "poisson_mesher"

        self._run(cmd, step)
