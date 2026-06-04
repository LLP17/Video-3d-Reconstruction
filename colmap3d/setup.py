from setuptools import setup, find_packages

setup(
    name="colmap3d",
    version="1.0.0",
    description="COLMAP 3D reconstruction pipeline and visualizer",
    packages=find_packages(exclude=["tests*", "docs*"]),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24",
        "opencv-python>=4.8",
        "open3d>=0.17",
        "plotly>=5.18",
        "dash>=2.14",
        "Pillow>=10.0",
    ],
    entry_points={
        "console_scripts": [
            "colmap3d-run=scripts.run_pipeline:main",
            "colmap3d-viz=scripts.visualize:main",
        ]
    },
)
