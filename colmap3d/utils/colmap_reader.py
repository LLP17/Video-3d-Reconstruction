"""
Read COLMAP sparse reconstruction model files (binary and text formats).

Supports:
  cameras.bin / cameras.txt
  images.bin  / images.txt
  points3D.bin / points3D.txt
"""

import logging
import struct
from collections import namedtuple
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Named-tuple schemas
# ---------------------------------------------------------------------------

Camera = namedtuple("Camera", ["id", "model", "width", "height", "params"])
Image = namedtuple(
    "Image",
    ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3d_ids"],
)
Point3D = namedtuple("Point3D", ["id", "xyz", "rgb", "error", "image_ids", "point2d_idxs"])

# Camera model parameter counts
CAMERA_MODEL_PARAMS = {
    "SIMPLE_PINHOLE": 3,
    "PINHOLE": 4,
    "SIMPLE_RADIAL": 4,
    "RADIAL": 5,
    "OPENCV": 8,
    "OPENCV_FISHEYE": 8,
    "FULL_OPENCV": 12,
    "FOV": 5,
    "SIMPLE_RADIAL_FISHEYE": 4,
    "RADIAL_FISHEYE": 5,
    "THIN_PRISM_FISHEYE": 12,
}

CAMERA_MODEL_IDS = {
    0: "SIMPLE_PINHOLE",
    1: "PINHOLE",
    2: "SIMPLE_RADIAL",
    3: "RADIAL",
    4: "OPENCV",
    5: "OPENCV_FISHEYE",
    6: "FULL_OPENCV",
    7: "FOV",
    8: "SIMPLE_RADIAL_FISHEYE",
    9: "RADIAL_FISHEYE",
    10: "THIN_PRISM_FISHEYE",
}


# ---------------------------------------------------------------------------
# Binary readers
# ---------------------------------------------------------------------------

def _read_cameras_bin(path: Path) -> Dict[int, Camera]:
    cameras = {}
    with open(path, "rb") as f:
        n_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n_cameras):
            cam_id, model_id, width, height = struct.unpack("<IiQQ", f.read(24))
            model_name = CAMERA_MODEL_IDS[model_id]
            n_params = CAMERA_MODEL_PARAMS[model_name]
            params = struct.unpack(f"<{n_params}d", f.read(8 * n_params))
            cameras[cam_id] = Camera(cam_id, model_name, width, height, np.array(params))
    return cameras


def _read_images_bin(path: Path) -> Dict[int, Image]:
    images = {}
    with open(path, "rb") as f:
        n_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n_images):
            img_id = struct.unpack("<I", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)))  # qw qx qy qz
            tvec = np.array(struct.unpack("<3d", f.read(24)))
            cam_id = struct.unpack("<I", f.read(4))[0]
            # read null-terminated image name
            name_bytes = b""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name_bytes += c
            name = name_bytes.decode("utf-8")
            n_pts2d = struct.unpack("<Q", f.read(8))[0]
            xys = np.zeros((n_pts2d, 2), dtype=np.float64)
            pt3d_ids = np.full(n_pts2d, -1, dtype=np.int64)
            for j in range(n_pts2d):
                x, y = struct.unpack("<2d", f.read(16))
                pt3d_id = struct.unpack("<q", f.read(8))[0]
                xys[j] = [x, y]
                pt3d_ids[j] = pt3d_id
            images[img_id] = Image(img_id, qvec, tvec, cam_id, name, xys, pt3d_ids)
    return images


def _read_points3d_bin(path: Path) -> Dict[int, Point3D]:
    points3d = {}
    with open(path, "rb") as f:
        n_points = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n_points):
            pt_id = struct.unpack("<Q", f.read(8))[0]
            xyz = np.array(struct.unpack("<3d", f.read(24)))
            rgb = np.array(struct.unpack("<3B", f.read(3)), dtype=np.uint8)
            error = struct.unpack("<d", f.read(8))[0]
            track_length = struct.unpack("<Q", f.read(8))[0]
            track = struct.unpack(f"<{2*track_length}I", f.read(8 * track_length))
            image_ids = np.array(track[0::2], dtype=np.int32)
            point2d_idxs = np.array(track[1::2], dtype=np.int32)
            points3d[pt_id] = Point3D(pt_id, xyz, rgb, error, image_ids, point2d_idxs)
    return points3d


# ---------------------------------------------------------------------------
# Text readers
# ---------------------------------------------------------------------------

def _read_cameras_txt(path: Path) -> Dict[int, Camera]:
    cameras = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            model = parts[1]
            width, height = int(parts[2]), int(parts[3])
            params = np.array([float(p) for p in parts[4:]])
            cameras[cam_id] = Camera(cam_id, model, width, height, params)
    return cameras


def _read_images_txt(path: Path) -> Dict[int, Image]:
    images = {}
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        img_id = int(parts[0])
        qvec = np.array([float(x) for x in parts[1:5]])
        tvec = np.array([float(x) for x in parts[5:8]])
        cam_id = int(parts[8])
        name = parts[9]
        # 2D point line
        pts_parts = lines[i + 1].split() if i + 1 < len(lines) else []
        n = len(pts_parts) // 3
        xys = np.zeros((n, 2))
        pt3d_ids = np.full(n, -1, dtype=np.int64)
        for j in range(n):
            xys[j] = [float(pts_parts[j * 3]), float(pts_parts[j * 3 + 1])]
            pt3d_ids[j] = int(pts_parts[j * 3 + 2])
        images[img_id] = Image(img_id, qvec, tvec, cam_id, name, xys, pt3d_ids)
        i += 2
    return images


def _read_points3d_txt(path: Path) -> Dict[int, Point3D]:
    points3d = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            pt_id = int(parts[0])
            xyz = np.array([float(x) for x in parts[1:4]])
            rgb = np.array([int(x) for x in parts[4:7]], dtype=np.uint8)
            error = float(parts[7])
            track = parts[8:]
            n = len(track) // 2
            image_ids = np.array([int(track[j * 2]) for j in range(n)], dtype=np.int32)
            pt2d_idxs = np.array([int(track[j * 2 + 1]) for j in range(n)], dtype=np.int32)
            points3d[pt_id] = Point3D(pt_id, xyz, rgb, error, image_ids, pt2d_idxs)
    return points3d


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def read_model(
    model_dir: Path,
    logger: Optional[logging.Logger] = None,
) -> Tuple[Dict, Dict, Dict]:
    """
    Auto-detect binary vs text COLMAP model and read it.

    Returns
    -------
    (cameras, images, points3d) dicts keyed by their COLMAP IDs.
    """
    log = logger or logging.getLogger(__name__)
    model_dir = Path(model_dir)

    use_binary = (model_dir / "cameras.bin").exists()
    use_text = (model_dir / "cameras.txt").exists()

    if not use_binary and not use_text:
        log.error(f"No COLMAP model found in {model_dir}")
        return {}, {}, {}

    if use_binary:
        log.debug("Reading binary model…")
        cameras = _read_cameras_bin(model_dir / "cameras.bin")
        images = _read_images_bin(model_dir / "images.bin")
        points3d = _read_points3d_bin(model_dir / "points3D.bin")
    else:
        log.debug("Reading text model…")
        cameras = _read_cameras_txt(model_dir / "cameras.txt")
        images = _read_images_txt(model_dir / "images.txt")
        points3d = _read_points3d_txt(model_dir / "points3D.txt")

    return cameras, images, points3d


def qvec_to_rotation_matrix(qvec: np.ndarray) -> np.ndarray:
    """Convert a quaternion [qw, qx, qy, qz] to a 3×3 rotation matrix."""
    qw, qx, qy, qz = qvec / np.linalg.norm(qvec)
    return np.array([
        [1 - 2*qy**2 - 2*qz**2,   2*qx*qy - 2*qz*qw,   2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw,   1 - 2*qx**2 - 2*qz**2,   2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw,   2*qy*qz + 2*qx*qw,   1 - 2*qx**2 - 2*qy**2],
    ])


def get_camera_positions(images: Dict) -> np.ndarray:
    """Return (N, 3) array of camera centre positions in world space."""
    positions = []
    for img in images.values():
        R = qvec_to_rotation_matrix(img.qvec)
        t = img.tvec
        # Camera centre in world = -R^T @ t
        positions.append(-R.T @ t)
    return np.array(positions)
