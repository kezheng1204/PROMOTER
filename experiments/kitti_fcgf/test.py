import json
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from tqdm import tqdm

from vfmunsupreg.datasets.kitti.odometry import DISTANCE_BINS

from .config import common_parser, load_config
from .dataset import make_loader, sparse_scan
from .model import create_model


def _open3d_inputs(scan, descriptors, rng):
    points = scan["points"].numpy()
    features = descriptors.cpu().numpy()
    count = 8000
    if len(points) > count:
        indices = rng.permutation(len(points))[:count]
    elif len(points) < count:
        indices = rng.choice(len(points), count)
    else:
        indices = slice(None)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[indices]))
    feature = o3d.pipelines.registration.Feature()
    feature.data = features[indices].T
    return cloud, feature


def register(source, target, source_desc, target_desc, rng):
    source_cloud, source_feature = _open3d_inputs(source, source_desc, rng)
    target_cloud, target_feature = _open3d_inputs(target, target_desc, rng)
    registration = o3d.pipelines.registration
    return registration.registration_ransac_based_on_feature_matching(
        source_cloud, target_cloud, source_feature, target_feature, True, 0.6,
        registration.TransformationEstimationPointToPoint(False), 4,
        [registration.CorrespondenceCheckerBasedOnEdgeLength(0.95),
         registration.CorrespondenceCheckerBasedOnDistance(0.6)],
        registration.RANSACConvergenceCriteria(500000, 0.999),
    )


def registration_error(estimate, truth):
    rotation = estimate[:3, :3].T @ truth[:3, :3]
    angle = np.rad2deg(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    translation = np.linalg.norm(estimate[:3, 3] - truth[:3, 3])
    return float(angle), float(translation)


@torch.inference_mode()
def evaluate(model, loader, rng, label):
    accepted = []
    device = next(model.parameters()).device
    for batch in tqdm(loader, desc=label):
        sample = batch[0]
        source, target = sample["source"], sample["target"]
        source_desc = model(sparse_scan([source], device)).F
        target_desc = model(sparse_scan([target], device)).F
        result = register(source, target, source_desc, target_desc, rng)
        rre, rte = registration_error(result.transformation, sample["transform"])
        if len(result.correspondence_set) and rre < 5 and rte < 2:
            accepted.append((rre, rte))

    return {
        "pairs": len(loader.dataset), "successes": len(accepted),
        "RR": 100 * len(accepted) / len(loader.dataset),
        "RRE": float(np.mean([item[0] for item in accepted])) if accepted else None,
        "RTE": float(np.mean([item[1] for item in accepted])) if accepted else None,
    }


def main():
    parser = common_parser("Evaluate the student FCGF on KITTI with RANSAC")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = create_model().cuda().eval()
    model.load_state_dict(checkpoint.get("model", checkpoint))
    rng = np.random.RandomState(config["seed"])
    o3d.utility.random.seed(config["seed"])

    bins = {}
    for low, high in DISTANCE_BINS:
        label = f"[{low}, {high})"
        loader = make_loader(config, args.data_root, "test", (low, high))
        bins[label] = evaluate(model, loader, rng, label)
    results = {"mRR": float(np.mean([entry["RR"] for entry in bins.values()])), "bins": bins}
    output = json.dumps(results, indent=2)
    print(output)
    if args.results:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(output + "\n")


if __name__ == "__main__":
    main()
