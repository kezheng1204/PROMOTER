"""SC2-PCR hypothesis generation for PROMOTER's perceptual-geometric labeler."""

import torch
from torch.nn import functional as F


def transform(points, poses):
    return points @ poses[..., :3, :3].transpose(-1, -2) + poses[..., None, :3, 3]


def rigid_transform(source, target, weights):
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    source_center = (source * weights[..., None]).sum(dim=-2, keepdim=True)
    target_center = (target * weights[..., None]).sum(dim=-2, keepdim=True)
    covariance = ((source - source_center) * weights[..., None]).transpose(-1, -2) @ (
        target - target_center
    )
    u, _, vh = torch.linalg.svd(covariance)
    correction = torch.ones_like(u[..., 0, :])
    correction[..., -1] = torch.linalg.det(vh.transpose(-1, -2) @ u.transpose(-1, -2))
    rotation = (vh.transpose(-1, -2) * correction[..., None, :]) @ u.transpose(-1, -2)
    translation = target_center.squeeze(-2) - (rotation @ source_center.transpose(-1, -2)).squeeze(-1)
    poses = torch.eye(4, device=source.device, dtype=source.dtype).repeat(len(source), 1, 1)
    poses[:, :3, :3] = rotation
    poses[:, :3, 3] = translation
    return poses


class Matcher:
    def __init__(self, inlier_threshold=0.6, compatibility_threshold=0.1,
                 num_iterations=20, seed_ratio=0.2, nms_radius=0.6):
        self.inlier_threshold = inlier_threshold
        self.compatibility_threshold = compatibility_threshold
        self.num_iterations = num_iterations
        self.seed_ratio = seed_ratio
        self.nms_radius = nms_radius

    def _leading_eigenvector(self, matrix):
        vector = torch.ones_like(matrix[..., :1])
        for _ in range(self.num_iterations):
            vector = F.normalize(matrix @ vector, dim=-2)
        return vector.squeeze(-1)

    def propose(self, source, target, count):
        source_dist = torch.cdist(source, source)
        difference = (source_dist - torch.cdist(target, target)).abs()
        threshold = self.compatibility_threshold
        compatibility = (1 - (difference / threshold).square()).clamp_min_(0)
        confidence = self._leading_eigenvector(compatibility)
        del compatibility
        local_max = ((confidence[:, None] >= confidence) | (source_dist >= self.nms_radius)).all(dim=1)
        n_seeds = max(1, int(len(source) * self.seed_ratio))
        seeds = (confidence * local_max).topk(n_seeds).indices

        compatible = difference < threshold
        tight = (difference < threshold / 2).float()
        second_order = (tight[seeds] @ tight) * compatible[seeds]
        coarse = second_order.topk(min(30, len(source)), dim=1).indices
        coarse_difference = difference[coarse[..., None], coarse[:, None, :]]
        coarse_compat = (coarse_difference < threshold).float()
        consensus = (coarse_compat[:, :1] @ coarse_compat).squeeze(1)
        fine = coarse.gather(1, consensus.topk(min(20, coarse.size(1)), dim=1).indices)
        fine_difference = difference[fine[..., None], fine[:, None, :]]
        weights = (1 - (fine_difference / threshold).square()).clamp_min_(0)
        weights.diagonal(dim1=-2, dim2=-1).zero_()
        poses = rigid_transform(source[fine], target[fine], self._leading_eigenvector(weights))
        fitness = self.inlier_counts(source, target, poses)
        return poses[fitness.topk(min(count, len(poses))).indices]

    def inlier_counts(self, source, target, poses):
        distances = (transform(source, poses) - target).norm(dim=-1)
        return (distances < self.inlier_threshold).sum(dim=-1)

    def refine(self, source, target, pose, steps):
        previous = None
        for _ in range(steps):
            distances = (transform(source, pose) - target).norm(dim=-1)
            inliers = distances < 1.2
            count = int(inliers.sum())
            if count < 3 or count == previous:
                break
            previous = count
            weights = 1 / (1 + (distances[inliers] / 1.2).square())
            pose = rigid_transform(source[None, inliers], target[None, inliers], weights[None])[0]
        return pose
