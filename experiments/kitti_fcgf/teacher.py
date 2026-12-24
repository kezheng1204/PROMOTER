from pathlib import Path

import numpy as np
import torch
from pytorch3d.ops import knn_points
from torch import nn
from torch.nn import functional as F

from vfmunsupreg.datasets.kitti import odometry
from vfmunsupreg.modules.adapter.adapi import AdaPI, project, sample_features
from vfmunsupreg.modules.depth_anything_v2.dpt import load_small
from vfmunsupreg.modules.sc2pcr.SC2_PCR import Matcher, transform

from .model import create_model


def nearest(source, target):
    result = knn_points(source[None], target[None], K=1)
    return result.dists[0, :, 0], result.idx[0, :, 0]


class PGL(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.matcher = Matcher(inlier_threshold=config["inlier_threshold"])
        self.proposals = config["matching_points"]
        self.candidates = config["pose_candidates"]
        self.radius = config["rediscovery_radius"]
        path = Path(odometry.__file__).with_name("range_similarity.npz")
        with np.load(path, allow_pickle=False) as maps:
            for index in range(6):
                self.register_buffer(f"range_map_{index}", torch.from_numpy(maps[str(index)]),
                                     persistent=False)

    def _matches(self, source, target, num_samples):
        distances, match = nearest(source, target)
        weights = distances.clamp_min(torch.finfo(distances.dtype).eps).reciprocal()
        selected = torch.multinomial(weights, min(num_samples, len(source)), replacement=False)
        return selected, match[selected]

    @torch.no_grad()
    def forward(self, sample, source, target, source_desc, target_desc, source_map, target_map):
        first, second = self._matches(source_desc, target_desc, self.proposals)
        reverse_second, reverse_first = self._matches(target_desc, source_desc, self.proposals)
        first = torch.cat((first, reverse_first))
        second = torch.cat((second, reverse_second))

        # Spatial filtering from EYOC [CVPR 24]
        # https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Extend_Your_Own_Correspondences_Unsupervised_Distant_Point_Cloud_Registration_by_CVPR_2024_paper.html
        range0, range1 = source["ranges"][first], target["ranges"][second]
        gap = sample["frames"][1] - sample["frames"][0]
        index = min(gap // 5, 5)
        # Statistics (range_map_{index}) from EYOC's official implementation:
        # https://github.com/liuQuan98/EYOC
        table = getattr(self, f"range_map_{index}")
        col = (torch.minimum(range0, range1) / 5).long().clamp_max(table.size(1) - 1)
        row_step = (1, 1.5, 2, 2.5, 2.5, 2.5)[index]
        row = ((range0 - range1).abs() / row_step).long().clamp_max(table.size(0) - 1)
        keep = table[row, col] > 0.3
        xyz0, xyz1 = source["points"], target["points"]
        matched0, matched1 = xyz0[first[keep]], xyz1[second[keep]]
        if len(matched0) < 3:
            return first.new_empty((0, 2)), None

        poses = self.matcher.propose(matched0[:8000], matched1[:8000], self.candidates)
        poses = torch.stack([self.matcher.refine(matched0, matched1, pose, 2) for pose in poses])
        fitness = self.matcher.inlier_counts(matched0, matched1, poses)
        source_grid, source_visible = project(xyz0, source["camera"])
        sample_points = xyz0[source_visible]
        source_features = sample_features(source_map, source_grid[source_visible])
        perception = []
        for pose in poses:
            target_grid, target_visible = project(transform(sample_points, pose), target["camera"])
            if target_visible.any():
                target_features = sample_features(target_map, target_grid[target_visible])
                score = (1 + F.cosine_similarity(source_features[target_visible], target_features)) / 2
                perception.append(score.mean())
            else:
                perception.append(xyz0.new_zeros(()))
        scores = torch.stack(perception) * fitness
        best = scores.argmax() if scores.any() else fitness.argmax()
        aligned = transform(xyz0, poses[best])
        distances, matches = nearest(aligned, xyz1)
        source_ids = torch.where(distances <= self.radius ** 2)[0]
        return torch.stack((source_ids, matches[source_ids]), dim=1), poses[best]


class Teacher(nn.Module):
    def __init__(self, config, weights):
        super().__init__()
        self.model = create_model()
        self.adapter = AdaPI(64, config["data"]["voxel_size"])
        self.labeler = PGL(config["pgl"])
        self.visual_model = load_small()
        self.visual_model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.visual_model.eval().requires_grad_(False)

    @torch.no_grad()
    def visual_features(self, scans):
        self.visual_model.eval()
        # Process one view at a time to bound the frozen VFM's activation memory.
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            return [self.visual_model(scan["image"][None])[1][0].float() for scan in scans]

    def encode(self, sparse, scans, image_features):
        coarse, skips = self.model.encode(sparse)
        coarse, balance = self.adapter(coarse, scans, image_features)
        return self.model.decode(coarse, skips), balance

    @torch.no_grad()
    def update_backbone(self, student, decay):
        for teacher_param, student_param in zip(self.model.parameters(), student.parameters()):
            teacher_param.lerp_(student_param, 1 - decay)
        for teacher_buffer, student_buffer in zip(self.model.buffers(), student.buffers()):
            if teacher_buffer.is_floating_point():
                teacher_buffer.lerp_(student_buffer, 1 - decay)
            else:
                teacher_buffer.copy_(student_buffer)
