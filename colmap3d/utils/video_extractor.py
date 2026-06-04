"""
Video frame extraction using OpenCV.
"""

import logging
from pathlib import Path
from typing import Optional

import cv2


def extract_frames(
    video_path: Path,
    output_dir: Path,
    fps: float = 2.0,
    max_frames: Optional[int] = None,
    logger: Optional[logging.Logger] = None,
) -> int:
    """
    Extract frames from a video file at the specified frame rate.

    Parameters
    ----------
    video_path : Path
        Path to the input video file.
    output_dir : Path
        Directory where extracted frames (JPEG) will be saved.
    fps : float
        Target frames-per-second to extract (e.g. 2.0 → every 0.5 s).
    max_frames : int, optional
        Cap the total number of frames extracted (useful for testing).
    logger : Logger, optional

    Returns
    -------
    int
        Number of frames successfully extracted.
    """
    log = logger or logging.getLogger(__name__)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.error(f"Cannot open video: {video_path}")
        return 0

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_video_frames / video_fps if video_fps > 0 else 0

    log.info(f"  Video FPS     : {video_fps:.2f}")
    log.info(f"  Total frames  : {total_video_frames}")
    log.info(f"  Duration      : {duration_s:.1f}s")
    log.info(f"  Extract at    : {fps:.2f} fps")

    # How many source frames to skip between extracted frames
    frame_interval = max(1, int(round(video_fps / fps)))

    frame_idx = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            out_path = output_dir / f"frame_{saved:06d}.jpg"
            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1

            if saved % 20 == 0:
                log.debug(f"  Extracted {saved} frames…")

            if max_frames and saved >= max_frames:
                log.info(f"  Reached max_frames cap ({max_frames}). Stopping.")
                break

        frame_idx += 1

    cap.release()
    log.info(f"  Extraction complete: {saved} frames saved to {output_dir}")
    return saved
