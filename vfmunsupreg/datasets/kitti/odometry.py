from functools import lru_cache
from pathlib import Path

import cv2
import MinkowskiEngine as ME
import numpy as np
import torch
from torch.utils.data import Dataset


SPLITS = {"train": range(6), "val": range(6, 8), "test": range(8, 11)}
DISTANCE_BINS = ((40, 50), (30, 40), (20, 30), (10, 20), (5, 10))

# RGB means and standard deviations computed from KITTI odometry images.
KITTI_MEAN = np.array([0.60990811, 0.64499232, 0.63401157], dtype=np.float32)
KITTI_STD = np.array([0.5225963, 0.5385259, 0.54862954], dtype=np.float32)

def _homogeneous(rows):
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3] = np.asarray(rows).reshape(3, 4)
    return matrix


def _augment(points, scale):
    axis = np.random.rand(3) - 0.5
    axis /= np.linalg.norm(axis)
    angle = (np.random.rand() - 0.5) * np.deg2rad(np.pi / 4)
    rotation = cv2.Rodrigues(axis * angle)[0]
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = -scale * (rotation @ points.mean(axis=0))
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32), transform


class KittiPairs(Dataset):
    def __init__(self, root, split, voxel_size, image_size=350, distance_bin=None):
        self.root = Path(root)
        self.split = split
        self.voxel_size = voxel_size
        self.image_size = image_size
        self.sequences = {}
        self.pairs = []
        for seq in SPLITS[split]:
            sequence = self.root / "sequences" / f"{seq:02d}"
            scans = sorted((sequence / "velodyne").glob("*.bin"))
            if len(scans) < 2:
                raise FileNotFoundError(f"Expected KITTI scans under {sequence / 'velodyne'}")
            frames = [int(scan.stem) for scan in scans]
            scan_ids = set(frames)
            calib = {}
            for line in (sequence / "calib.txt").read_text().splitlines():
                key, values = line.split(":", 1)
                if key in {"P2", "Tr"}:
                    calib[key] = _homogeneous(np.fromstring(values, sep=" "))
            self.sequences[seq] = sequence, frames, scan_ids, calib
            if split != "train":
                self.pairs.extend(self._distance_pairs(seq, distance_bin))
        if split == "train":
            self.set_training_gaps(1, 1)
        elif split == "test":
            self.pairs = self.pairs[::3]
        if not self.pairs:
            raise ValueError(f"No pairs for KITTI {split} {distance_bin or ''}")

    @lru_cache(maxsize=11)
    def _poses(self, seq):
        extrinsic = self.sequences[seq][3]["Tr"]
        filename = self.root / "poses" / f"{seq:02d}.txt"
        return np.stack([
            np.linalg.inv(extrinsic) @ _homogeneous(row) @ extrinsic
            for row in np.loadtxt(filename, ndmin=2)
        ])

    def set_training_gaps(self, minimum, maximum):
        self.pairs = []
        for seq, (_, frames, scan_ids, _) in self.sequences.items():
            rng = np.random.RandomState(0)
            first = frames[0]
            while first in scan_ids:
                second = first + rng.randint(minimum, maximum + 1)
                if second in scan_ids:
                    self.pairs.append((seq, first, second))
                    first += 11
                else:
                    first += 1

    def _distance_pairs(self, seq, distance_bin):
        low, high = distance_bin
        _, frames, scan_ids, _ = self.sequences[seq]
        positions = self._poses(seq)[:, :3, 3]
        rng = np.random.RandomState(0)
        selected = []
        first = frames[0]
        while first in scan_ids:
            threshold = rng.uniform(low, high)
            distance = np.linalg.norm(
                positions[first:first + int(10 * high)] - positions[first], axis=1
            )
            crossing = np.flatnonzero(distance > threshold)
            if crossing.size and first + crossing[0] - 1 in scan_ids:
                second = first + int(crossing[0]) - 1
                selected.append((seq, first, second))
                first += 11
            else:
                first += 1
        return selected

    def _image(self, sequence, frame, projection):
        filename = sequence / "image_2" / f"{frame:06d}.png"
        image = cv2.imread(str(filename), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(filename)
        height, width = image.shape[:2]
        crop_h, crop_w = 370, 1220
        if height < crop_h or width < crop_w:
            raise ValueError(f"Unexpected KITTI image shape {image.shape} in {filename}")
        top, left = height // 2 - crop_h // 2, width // 2 - crop_w // 2
        image = image[top:top + crop_h, left:left + crop_w, ::-1]
        size = (round(self.image_size * crop_w / crop_h / 14) * 14, self.image_size)
        image = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
        image = (image - KITTI_MEAN) / KITTI_STD

        # Convert camera projection directly to the grid_sample coordinate system.
        projection = projection.copy()
        projection[0] = (2 / (crop_w - 1)) * (projection[0] - left * projection[2]) - projection[2]
        projection[1] = (2 / (crop_h - 1)) * (projection[1] - top * projection[2]) - projection[2]
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), projection[:3]

    def _scan(self, sequence, frame, projection, scale):
        filename = sequence / "velodyne" / f"{frame:06d}.bin"
        points = np.fromfile(filename, dtype=np.float32).reshape(-1, 4)[:, :3]
        item = {}
        if self.split == "train":
            ranges = np.linalg.norm(points, axis=1)
            points, augmentation = _augment(points, scale)
            image, camera = self._image(sequence, frame, projection @ np.linalg.inv(augmentation))
            item.update(image=image, camera=torch.from_numpy(camera.astype(np.float32)))
            item["ranges"] = torch.from_numpy(ranges)
            item["augmentation"] = augmentation
        indices = np.floor(points / self.voxel_size).astype(np.int32)
        indices, keep = ME.utils.sparse_quantize(indices, return_index=True)
        item.update(points=torch.from_numpy(points[keep]), coordinates=torch.as_tensor(indices))
        if self.split == "train":
            item["ranges"] = item["ranges"][keep]
        return item

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        seq, first, second = self.pairs[index]
        sequence, _, _, calibration = self.sequences[seq]
        scale = 1.0
        if self.split == "train" and np.random.rand() < 0.95:
            scale = np.random.uniform(0.8, 1.2)
        projection = calibration["P2"] @ calibration["Tr"]
        item = {
            "source": self._scan(sequence, first, projection, scale),
            "target": self._scan(sequence, second, projection, scale),
            "sequence": seq,
            "frames": (first, second),
        }
        if self.split != "train":
            item["transform"] = self.relative_pose(seq, first, second)
        return item


    def relative_pose(self, seq, first, second):
        poses = self._poses(seq)
        return np.linalg.solve(poses[second], poses[first])
