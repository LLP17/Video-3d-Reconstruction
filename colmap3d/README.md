# colmap3d — Video-to-3D Reconstruction Pipeline

A clean, well-structured Python toolkit that takes a **video file** and produces a full **3D reconstruction** using [COLMAP](https://colmap.github.io/). Includes an interactive 3D viewer (desktop GUI via Open3D and browser-based via Plotly/Dash).

```
video.mp4  →  frame extraction  →  SfM (sparse)  →  MVS (dense)  →  mesh  →  visualize
```

---

## Table of Contents

1. [Features](#features)
2. [Project Structure](#project-structure)
3. [Prerequisites](#prerequisites)
4. [Installation](#installation)
5. [Quick Start](#quick-start)
6. [Running the Pipeline](#running-the-pipeline)
7. [Visualizing Results](#visualizing-results)
8. [Configuration & Quality Presets](#configuration--quality-presets)
9. [Output Directory Layout](#output-directory-layout)
10. [Troubleshooting](#troubleshooting)

---

## Features

- **One command** to go from video → 3D model
- Four quality presets: `low`, `medium`, `high`, `extreme`
- Sparse SfM (Structure-from-Motion) via COLMAP Mapper
- Dense MVS (Multi-View Stereo) via PatchMatch Stereo + Stereo Fusion
- Poisson / Delaunay mesh generation
- **Desktop viewer** — Open3D (point clouds, camera frustums, mesh)
- **Browser viewer** — Plotly/Dash (no GPU/GUI required, works over SSH)
- Human-readable text export of the COLMAP model
- Full pipeline log saved to disk

---

## Project Structure

```
colmap3d/
├── scripts/
│   ├── run_pipeline.py     # Main entry point — video → reconstruction
│   └── visualize.py        # Visualisation entry point
├── config/
│   └── settings.py         # Quality presets & PipelineConfig dataclass
├── utils/
│   ├── video_extractor.py  # OpenCV frame extraction
│   ├── colmap_runner.py    # COLMAP CLI wrapper
│   ├── colmap_reader.py    # Binary/text COLMAP model reader
│   └── logger.py           # Logging setup
├── visualizer/
│   ├── sparse_viewer.py    # Open3D sparse point cloud viewer
│   ├── dense_viewer.py     # Open3D dense PLY / mesh viewer
│   ├── camera_viewer.py    # Open3D camera trajectory viewer
│   └── web_viewer.py       # Plotly/Dash browser viewer
├── output/                 # Reconstruction results (git-ignored)
├── requirements.txt
├── setup.py
└── README.md
```

---

## Prerequisites

### 1. COLMAP

Install COLMAP **before** anything else.

**Ubuntu / Debian**
```bash
sudo apt-get install colmap
```

**macOS (Homebrew)**
```bash
brew install colmap
```

**Windows / manual build**  
Download a pre-built binary from https://github.com/colmap/colmap/releases  
and add the folder to your `PATH`.

Verify the installation:
```bash
colmap --version
# COLMAP 3.x.x ...
```

### 2. Python ≥ 3.9

```bash
python --version
# Python 3.9+ required
```

### 3. (Optional) NVIDIA GPU

COLMAP's feature extraction and PatchMatch Stereo are significantly faster with a CUDA-capable GPU. The pipeline works on CPU too — just add `--no-gpu`.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/colmap3d.git
cd colmap3d

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. (Optional) Install as a package with CLI entry points
pip install -e .
```

---

## Quick Start

```bash
# Run the full pipeline on a video (medium quality, GPU enabled)
python scripts/run_pipeline.py --video /path/to/your_video.mp4

# Then visualize all results
python scripts/visualize.py --project output/your_video
```

---

## Running the Pipeline

```
python scripts/run_pipeline.py --video <VIDEO> [OPTIONS]
```

### Required argument

| Argument | Description |
|---|---|
| `--video PATH` | Path to the input video file (MP4, MOV, AVI, MKV …) |

### Options

| Argument | Default | Description |
|---|---|---|
| `--output DIR` | `output/<video_name>` | Custom output directory |
| `--fps FLOAT` | `2.0` | Frames per second to extract from the video |
| `--quality` | `medium` | Quality preset: `low` \| `medium` \| `high` \| `extreme` |
| `--camera-model` | `OPENCV` | COLMAP camera model: `SIMPLE_RADIAL` \| `RADIAL` \| `OPENCV` \| `FULL_OPENCV` |
| `--skip-dense` | — | Stop after sparse SfM (no MVS depth maps) |
| `--skip-mesh` | — | Skip mesh generation, keep fused.ply only |
| `--matching-method` | `exhaustive` | `exhaustive` \| `sequential` \| `vocab_tree` |
| `--colmap-path` | `colmap` | Path to COLMAP binary if not on PATH |
| `--gpu` / `--no-gpu` | GPU on | Enable / disable GPU acceleration |
| `-v, --verbose` | — | Print DEBUG-level output to console |

### Examples

```bash
# Minimal — just the video path
python scripts/run_pipeline.py --video tour.mp4

# Higher quality at 3 fps, custom output location
python scripts/run_pipeline.py \
    --video tour.mp4 \
    --fps 3 \
    --quality high \
    --output output/tour_hq

# Sparse reconstruction only (fast, no GPU)
python scripts/run_pipeline.py \
    --video tour.mp4 \
    --skip-dense \
    --no-gpu

# Sequential matching (faster for video, assumes frame continuity)
python scripts/run_pipeline.py \
    --video tour.mp4 \
    --matching-method sequential

# Full pipeline with verbose logging
python scripts/run_pipeline.py --video tour.mp4 -v
```

---

## Visualizing Results

```
python scripts/visualize.py --project <OUTPUT_DIR> [OPTIONS]
```

### Options

| Argument | Default | Description |
|---|---|---|
| `--mode` | `all` | What to show: `sparse` \| `dense` \| `mesh` \| `cameras` \| `all` |
| `--web` | — | Launch the browser-based viewer (no OpenGL needed) |
| `--port INT` | `8080` | Port for web viewer |
| `--export` | — | Save screenshots to `<output>/visualizations/` |
| `--point-size` | `2.0` | Point size in Open3D renderers |
| `--background` | `black` | `black` \| `white` \| `grey` |

### Desktop viewer (Open3D)

```bash
# Show everything — sparse cloud, cameras, dense cloud, mesh
python scripts/visualize.py --project output/tour

# Sparse point cloud only
python scripts/visualize.py --project output/tour --mode sparse

# Camera trajectory with trajectory line
python scripts/visualize.py --project output/tour --mode cameras

# Dense point cloud
python scripts/visualize.py --project output/tour --mode dense

# Mesh
python scripts/visualize.py --project output/tour --mode mesh
```

Open3D keyboard controls:

| Key | Action |
|---|---|
| Left-drag | Rotate |
| Right-drag / Middle-drag | Pan |
| Scroll | Zoom |
| `R` | Reset view |
| `Q` / Close | Quit |

### Browser viewer (headless / SSH)

```bash
python scripts/visualize.py --project output/tour --web
# → Open http://localhost:8080 in your browser
```

The Plotly viewer supports:
- Rotate (left-drag), pan (right-drag), zoom (scroll)
- Toggle individual traces via the legend
- Hover labels on camera positions
- Sub-sampled dense cloud (200k points max) for smooth interaction

```bash
# Custom port
python scripts/visualize.py --project output/tour --web --port 9090
```

### Export screenshots

```bash
python scripts/visualize.py --project output/tour --export
# Saves: output/tour/visualizations/sparse.png
#        output/tour/visualizations/cameras.png
#        output/tour/visualizations/dense.png
#        output/tour/visualizations/mesh.png
```

---

## Configuration & Quality Presets

| Preset | Max image size | Features | Matches | Notes |
|---|---|---|---|---|
| `low` | 1000 px | 2 048 | 8 192 | Fast, rough — good for testing |
| `medium` | 2000 px | 8 192 | 32 768 | Balanced — default |
| `high` | 3200 px | 16 384 | 65 536 | Good quality, longer runtime |
| `extreme` | 4000 px | 32 768 | 131 072 | Maximum detail, GPU strongly recommended |

To customise parameters beyond the presets, edit `config/settings.py` or subclass `PipelineConfig`.

---

## Output Directory Layout

```
output/<video_name>/
├── pipeline.log            ← Full pipeline log
├── images/                 ← Extracted video frames (JPEG)
│   ├── frame_000000.jpg
│   └── ...
├── database.db             ← COLMAP feature database (SQLite)
├── sparse/
│   └── 0/
│       ├── cameras.bin     ← Camera intrinsics (binary)
│       ├── images.bin      ← Camera poses (binary)
│       ├── points3D.bin    ← Sparse 3D points (binary)
│       └── txt/
│           ├── cameras.txt ← Human-readable intrinsics
│           ├── images.txt  ← Human-readable poses
│           └── points3D.txt
├── dense/
│   ├── images/             ← Undistorted images
│   ├── sparse/             ← Undistorted sparse model
│   ├── stereo/             ← Depth maps & normal maps
│   └── fused.ply           ← Fused dense point cloud
├── mesh/
│   └── meshed-poisson.ply  ← Surface mesh
└── visualizations/         ← Screenshots (if --export used)
```

---

## Troubleshooting

**`colmap: command not found`**  
Add COLMAP to your PATH or pass `--colmap-path /path/to/colmap`.

**`No frames extracted`**  
Check that OpenCV can read the video: `python -c "import cv2; cap = cv2.VideoCapture('your.mp4'); print(cap.isOpened())"`. Some codecs need `opencv-python-headless` or `ffmpeg`.

**Sparse reconstruction produces 0 cameras**  
- Try `--fps 1` or `--fps 0.5` to get more overlap between frames.
- Switch to `--quality high` for more features.
- Use `--matching-method sequential` for continuous video footage.
- Ensure good lighting and sufficient texture in the scene.

**PatchMatch Stereo crashes / OOM**  
Use `--quality low` or add `--skip-dense`. Large image sets need significant VRAM.

**`open3d` not found**  
```bash
pip install open3d
```

**Web viewer `dash` not found**  
```bash
pip install dash plotly
```
