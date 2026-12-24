<h1 align="center">PROMOTER</h1>
<h3 align="center">Cross-Modal Prior-Guided Training with Visual Foundation Models for Unsupervised LiDAR Point Cloud Registration</h3>

<p align="center">
  Kezheng Xiong*, Shiyun Xu*, Sheng Ao, Mingming Wang, Siqi Shen, Chenglu Wen, and Cheng Wang<br>
  <sub>* Equal contribution</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.26093">arXiv</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#kitti-odometry">KITTI workflow</a> ·
  <a href="#citation">Citation</a>
</p>

## Overview

PROMOTER uses visual foundation models to train a LiDAR registration network without pose supervision. Outdoor scans are sparse, and only a fraction of their points fall within the camera's field of view. Despite this partial coverage, a frozen visual model helps the teacher identify reliable correspondences. At inference, the trained student registers LiDAR scans using the same inputs and number of parameters as the base registration model.

<p align="center">
  <img src="assets/pipeline.png" alt="PROMOTER pipeline showing AdaPI integrating visual features into the teacher, PGL mining pseudo-labels, and MAT guiding the LiDAR student" width="100%">
</p>

- **Adaptive Prior Integrator (AdaPI)** uses local 3D geometry to extract visual priors and routes points through different expert depths to inject those priors at the teacher's bottleneck.
- **Perceptual-Geometric Labeler (PGL)** combines geometric consistency with visual cues to mine correspondence pseudo-labels.
- **Matchability-Anchored Training (MAT)** transfers the teacher's matchability cues to the student, helping it learn from noisy pseudo-labels.

This repository provides code for training and evaluating PROMOTER on KITTI Odometry.

## Installation

The registration package requires **Python 3.10 or newer**.

| Dependency | Used for | Setup |
|:---|:---|:---|
| PyTorch | Training and inference | [PyTorch installation](https://pytorch.org/get-started/locally/) |
| MinkowskiEngine | FCGF implementation | [MinkowskiEngine installation](https://github.com/NVIDIA/MinkowskiEngine#installation) |
| PyTorch3D | Operations such as nearest-neighbor search | [PyTorch3D installation](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) |
| Open3D | RANSAC pose estimation for inference | Installed with the package |
| NumPy, OpenCV (`opencv-python-headless<4.12`), PyYAML, tqdm | Data loading, image processing, configuration, and progress reporting | Installed with the package |

Create and activate an isolated environment.

```bash
conda create -n promoter python=3.11 pip
conda activate promoter
```

Install CUDA-enabled PyTorch first, followed by MinkowskiEngine and PyTorch3D. Then install PROMOTER from the repository root.

```bash
python -m pip install -e .
```

## KITTI Odometry

### Prepare the data

Download the Velodyne scans, calibration files, and ground-truth poses from [KITTI Odometry downloads](https://www.cvlibs.net/datasets/kitti/eval_odometry.php). For training, also download the rectified left color images (`image_2`).

```text
KITTI_ROOT/
├── sequences/
│   ├── 00/
│   │   ├── calib.txt
│   │   ├── image_2/
│   │   │   └── 000000.png
│   │   └── velodyne/
│   │       └── 000000.bin
│   └── ...
└── poses/
    ├── 00.txt
    └── ...
```

The code uses ground-truth poses to compute diagnostic and benchmark metrics and to select validation and test pairs.

### Train

Download the [Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small/resolve/main/depth_anything_v2_metric_vkitti_vits.pth?download=true) checkpoint trained on VKITTI. Start training from the repository root.

```bash
python -m experiments.kitti_fcgf.trainval \
  --data-root /path/to/KITTI_ROOT \
  --vfm-weights /path/to/depth_anything_v2_metric_vkitti_vits.pth \
  --output-dir outputs/kitti-fcgf
```
The trainer saves the latest checkpoint as `latest.pth` and tracks the best checkpoint for each validation metric (IR, FMR, and RMSE) in `best_IR.pth`, `best_FMR.pth`, and `best_RMSE.pth`, respectively. To resume training, rerun the command with `--resume outputs/kitti-fcgf/latest.pth` and the original configuration.

### Evaluate

The evaluator uses the FCGF student with Velodyne scans, calibration files, and poses from sequences 08–10. Run evaluation from the repository root.

```bash
python -m experiments.kitti_fcgf.test \
  --data-root /path/to/KITTI_ROOT \
  --checkpoint outputs/kitti-fcgf/best_IR.pth \
  --results outputs/kitti-fcgf/test-results.json
```

If you trained with a custom voxel size or changed other settings used in evaluation, pass the training configuration with `--config`.

## Citation

```bibtex
@inproceedings{xiong2026crossmodal,
  title={Cross-Modal Prior-Guided Training with Visual Foundation Models for Unsupervised Li{DAR} Point Cloud Registration},
  author={Kezheng Xiong and Shiyun Xu and Sheng Ao and Mingming Wang and Siqi Shen and Chenglu Wen and Cheng Wang},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
}
```

## Acknowledgments

We thank the authors of these projects for sharing the code, statistics, and pretrained models used in this work.

- [FCGF](https://github.com/chrischoy/FCGF) provides the sparse descriptor backbone. 
- [SC²-PCR](https://github.com/ZhiChen902/SC2-PCR) provides robust pose estimation for pseudo-label mining. 
- [EYOC](https://github.com/liuQuan98/EYOC) introduced the progressive training strategy. It also provides the precomputed range-similarity statistics used to filter candidate correspondences. 
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and [VGGT](https://github.com/facebookresearch/vggt) are used as frozen visual backbones. 

