import MinkowskiEngine as ME
import torch
from torch.utils.data import DataLoader

from vfmunsupreg.datasets.kitti.odometry import KittiPairs


def collate_pairs(samples):
    return samples


def make_loader(config, root, split, distance_bin=None):
    training = split == "train"
    data = KittiPairs(
        root, split, config["data"]["voxel_size"], config["data"]["image_size"], distance_bin
    )
    return DataLoader(
        data,
        batch_size=config["train"]["batch_size"] if training else 1,
        shuffle=training,
        num_workers=config["data"]["workers"],
        collate_fn=collate_pairs,
        pin_memory=True,
    )


def sparse_scan(scans, device):
    coordinates = ME.utils.batched_coordinates([scan["coordinates"] for scan in scans], device=device)
    features = torch.ones((len(coordinates), 1), device=device)
    return ME.SparseTensor(
        features, coordinates=coordinates, minkowski_algorithm=ME.MinkowskiAlgorithm.MEMORY_EFFICIENT,
    )
