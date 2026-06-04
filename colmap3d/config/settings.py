"""
Pipeline configuration and quality presets.
"""

from dataclasses import dataclass, field
from typing import Dict, Any


# ---------------------------------------------------------------------------
# Quality presets
# ---------------------------------------------------------------------------

QUALITY_PRESETS: Dict[str, Dict[str, Any]] = {
    "low": {
        # Feature extraction
        "SiftExtraction.max_image_size": 1000,
        "SiftExtraction.max_num_features": 2048,
        # Exhaustive matching
        "SiftMatching.max_num_matches": 8192,
        # Mapper
        "Mapper.ba_global_max_num_iterations": 25,
        "Mapper.ba_global_max_refinements": 2,
        # Dense
        "PatchMatchStereo.max_image_size": 1000,
        "PatchMatchStereo.window_radius": 4,
        "PatchMatchStereo.num_samples": 7,
        "PatchMatchStereo.num_iterations": 3,
        "StereoFusion.min_num_pixels": 3,
    },
    "medium": {
        "SiftExtraction.max_image_size": 2000,
        "SiftExtraction.max_num_features": 8192,
        "SiftMatching.max_num_matches": 32768,
        "Mapper.ba_global_max_num_iterations": 50,
        "Mapper.ba_global_max_refinements": 5,
        "PatchMatchStereo.max_image_size": 2000,
        "PatchMatchStereo.window_radius": 5,
        "PatchMatchStereo.num_samples": 15,
        "PatchMatchStereo.num_iterations": 5,
        "StereoFusion.min_num_pixels": 5,
    },
    "high": {
        "SiftExtraction.max_image_size": 3200,
        "SiftExtraction.max_num_features": 16384,
        "SiftMatching.max_num_matches": 65536,
        "Mapper.ba_global_max_num_iterations": 100,
        "Mapper.ba_global_max_refinements": 5,
        "PatchMatchStereo.max_image_size": 3200,
        "PatchMatchStereo.window_radius": 5,
        "PatchMatchStereo.num_samples": 15,
        "PatchMatchStereo.num_iterations": 7,
        "StereoFusion.min_num_pixels": 5,
    },
    "extreme": {
        "SiftExtraction.max_image_size": 4000,
        "SiftExtraction.max_num_features": 32768,
        "SiftMatching.max_num_matches": 131072,
        "Mapper.ba_global_max_num_iterations": 200,
        "Mapper.ba_global_max_refinements": 5,
        "PatchMatchStereo.max_image_size": 4000,
        "PatchMatchStereo.window_radius": 7,
        "PatchMatchStereo.num_samples": 15,
        "PatchMatchStereo.num_iterations": 10,
        "StereoFusion.min_num_pixels": 5,
    },
}


@dataclass
class PipelineConfig:
    """Holds all configurable parameters for the COLMAP pipeline."""

    quality: str = "medium"
    camera_model: str = "OPENCV"
    use_gpu: bool = True

    # Feature extraction overrides
    max_image_size: int = None
    max_num_features: int = None

    # Matching overrides
    matching_method: str = "exhaustive"  # exhaustive | sequential | vocab_tree
    vocab_tree_path: str = None          # required for vocab_tree matching

    # Mapper overrides
    min_num_inliers: int = 15

    # Dense overrides
    dense_max_image_size: int = None

    # Mesh overrides
    mesh_method: str = "poisson"          # poisson | delaunay

    def get_sift_params(self) -> Dict[str, Any]:
        preset = QUALITY_PRESETS[self.quality].copy()
        params = {
            "SiftExtraction.use_gpu": int(self.use_gpu),
            "SiftExtraction.camera_model": self.camera_model,
            "SiftExtraction.max_image_size": preset["SiftExtraction.max_image_size"],
            "SiftExtraction.max_num_features": preset["SiftExtraction.max_num_features"],
        }
        if self.max_image_size:
            params["SiftExtraction.max_image_size"] = self.max_image_size
        if self.max_num_features:
            params["SiftExtraction.max_num_features"] = self.max_num_features
        return params

    def get_matching_params(self) -> Dict[str, Any]:
        preset = QUALITY_PRESETS[self.quality]
        return {
            "SiftMatching.use_gpu": int(self.use_gpu),
            "SiftMatching.max_num_matches": preset["SiftMatching.max_num_matches"],
        }

    def get_mapper_params(self) -> Dict[str, Any]:
        preset = QUALITY_PRESETS[self.quality]
        return {
            "Mapper.ba_global_max_num_iterations": preset["Mapper.ba_global_max_num_iterations"],
            "Mapper.ba_global_max_refinements": preset["Mapper.ba_global_max_refinements"],
            "Mapper.min_num_matches": self.min_num_inliers,
        }

    def get_dense_params(self) -> Dict[str, Any]:
        preset = QUALITY_PRESETS[self.quality]
        params = {
            "PatchMatchStereo.max_image_size": preset["PatchMatchStereo.max_image_size"],
            "PatchMatchStereo.window_radius": preset["PatchMatchStereo.window_radius"],
            "PatchMatchStereo.num_samples": preset["PatchMatchStereo.num_samples"],
            "PatchMatchStereo.num_iterations": preset["PatchMatchStereo.num_iterations"],
            "PatchMatchStereo.geom_consistency": int(True),
            "StereoFusion.min_num_pixels": preset["StereoFusion.min_num_pixels"],
        }
        if self.dense_max_image_size:
            params["PatchMatchStereo.max_image_size"] = self.dense_max_image_size
        return params
