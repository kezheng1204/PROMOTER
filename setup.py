from setuptools import find_packages, setup

setup(
    name="promoter-kitti",
    version="0.1.0",
    description="PROMOTER for KITTI odometry with FCGF and Depth Anything V2",
    python_requires=">=3.10",
    packages=find_packages(include=["vfmunsupreg", "vfmunsupreg.*", "experiments", "experiments.*"]),
    package_data={
        "experiments.kitti_fcgf": ["configs/*.yaml"],
        "vfmunsupreg.datasets.kitti": ["range_similarity.npz"],
        "vfmunsupreg.modules.depth_anything_v2": ["LICENSE"],
        "vfmunsupreg.modules.fcgf": ["LICENSE"],
        "vfmunsupreg.modules.sc2pcr": ["LICENSE"],
    },
    install_requires=["numpy", "opencv-python-headless<4.12", "open3d", "PyYAML", "tqdm"],
    entry_points={
        "console_scripts": [
            "promoter-train=experiments.kitti_fcgf.trainval:main",
            "promoter-test=experiments.kitti_fcgf.test:main",
        ]
    },
)
