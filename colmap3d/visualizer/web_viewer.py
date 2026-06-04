"""
Browser-based interactive viewer using Plotly + Dash.
No desktop GUI (OpenGL) required — works over SSH / headless servers.
"""

import logging
from pathlib import Path
from typing import Dict, Optional


def launch_web_viewer(
    project_dir: Path,
    cameras: Dict,
    images: Dict,
    points3d: Dict,
    dense_ply: Optional[Path] = None,
    mesh_ply: Optional[Path] = None,
    port: int = 8080,
    logger: Optional[logging.Logger] = None,
) -> None:
    """Start a Dash web app to explore reconstruction results in the browser."""
    log = logger or logging.getLogger(__name__)

    try:
        import dash
        from dash import dcc, html
        from dash.dependencies import Input, Output
        import plotly.graph_objects as go
        import numpy as np
    except ImportError:
        log.error(
            "dash and plotly are required for the web viewer.\n"
            "Install them with:  pip install dash plotly"
        )
        return

    from utils.colmap_reader import qvec_to_rotation_matrix

    app = dash.Dash(__name__)
    app.title = "COLMAP 3D Viewer"

    # ------------------------------------------------------------------ #
    # Build traces
    # ------------------------------------------------------------------ #
    traces = []

    # Sparse point cloud
    if points3d:
        xyz = np.array([p.xyz for p in points3d.values()])
        rgb = np.array([p.rgb for p in points3d.values()], dtype=np.uint8)
        colors = [f"rgb({r},{g},{b})" for r, g, b in rgb]
        traces.append(
            go.Scatter3d(
                x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
                mode="markers",
                marker=dict(size=1.5, color=colors, opacity=0.8),
                name="Sparse Points",
                hoverinfo="skip",
            )
        )

    # Camera centres + trajectory
    if images:
        cam_xyz = []
        for img in sorted(images.values(), key=lambda i: i.name):
            R = qvec_to_rotation_matrix(img.qvec)
            cam_xyz.append(-R.T @ img.tvec)
        cam_xyz = np.array(cam_xyz)
        traces.append(
            go.Scatter3d(
                x=cam_xyz[:, 0], y=cam_xyz[:, 1], z=cam_xyz[:, 2],
                mode="lines+markers",
                line=dict(color="orange", width=3),
                marker=dict(size=4, color="lime", symbol="diamond"),
                name="Camera Trajectory",
            )
        )

    # Dense point cloud (sub-sample for performance)
    if dense_ply and dense_ply.exists():
        try:
            import open3d as o3d
            pcd = o3d.io.read_point_cloud(str(dense_ply))
            pts = np.asarray(pcd.points)
            cols = np.asarray(pcd.colors)
            # Sub-sample to at most 200k points for browser perf
            if len(pts) > 200_000:
                idx = np.random.choice(len(pts), 200_000, replace=False)
                pts, cols = pts[idx], cols[idx]
            colors = [
                f"rgb({int(r*255)},{int(g*255)},{int(b*255)})"
                for r, g, b in cols
            ]
            traces.append(
                go.Scatter3d(
                    x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                    mode="markers",
                    marker=dict(size=1, color=colors, opacity=0.7),
                    name="Dense Points",
                    hoverinfo="skip",
                )
            )
        except ImportError:
            log.warning("open3d not available — dense PLY skipped in web viewer.")

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #
    scene_layout = dict(
        bgcolor="#111",
        xaxis=dict(showbackground=False, color="#888"),
        yaxis=dict(showbackground=False, color="#888"),
        zaxis=dict(showbackground=False, color="#888"),
        aspectmode="data",
    )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=f"COLMAP Reconstruction — {project_dir.name}", font=dict(color="white")),
        paper_bgcolor="#111",
        plot_bgcolor="#111",
        font=dict(color="white"),
        legend=dict(bgcolor="#222", bordercolor="#444", borderwidth=1),
        scene=scene_layout,
        margin=dict(l=0, r=0, t=40, b=0),
    )

    # ------------------------------------------------------------------ #
    # Dash app
    # ------------------------------------------------------------------ #
    app.layout = html.Div(
        style={"backgroundColor": "#111", "height": "100vh", "fontFamily": "monospace"},
        children=[
            html.H3(
                f"COLMAP 3D Viewer — {project_dir.name}",
                style={"color": "#0f0", "padding": "10px 20px", "margin": 0},
            ),
            html.Div(
                style={"padding": "0 20px 5px", "color": "#888"},
                children=[
                    html.Span(f"Points: {len(points3d):,}  " if points3d else ""),
                    html.Span(f"Cameras: {len(images):,}  " if images else ""),
                    html.Span(f"Dense PLY: {'✓' if dense_ply and dense_ply.exists() else '✗'}"),
                ],
            ),
            dcc.Graph(
                id="viewer-3d",
                figure=fig,
                style={"height": "calc(100vh - 80px)"},
                config={"scrollZoom": True},
            ),
        ],
    )

    log.info(f"\n  Web viewer ready →  http://localhost:{port}")
    log.info("  Press Ctrl+C to stop.\n")
    app.run(debug=False, port=port)
