import MinkowskiEngine as ME
import torch
from pytorch3d.ops import knn_points
from torch import nn
from torch.nn import functional as F


def project(points, camera):
    projected = points @ camera[:, :3].T + camera[:, 3]
    depth = projected[:, 2]
    grid = projected[:, :2] / depth.clamp_min(1e-6)[:, None]
    return grid, (depth > 0) & (grid.abs() <= 1).all(dim=1)


def sample_features(features, grid):
    return F.grid_sample(
        features[None], grid[None, None], mode="bilinear", align_corners=True
    )[0, :, 0].T


class ExpertBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(nn.Linear(channels, 2 * channels), nn.GELU(),
                                 nn.Linear(2 * channels, channels))

    def forward(self, points, visual):
        attended, _ = self.cross_attention(
            self.norm1(points)[None], visual[None], visual[None], need_weights=False
        )
        points = points + attended[0]
        return points + self.ffn(self.norm2(points))


class AdaPI(nn.Module):
    def __init__(self, visual_channels, voxel_size, channels=256):
        super().__init__()
        self.voxel_size = voxel_size
        self.graph = nn.Sequential(nn.Linear(6, channels), nn.GELU(), nn.Linear(channels, channels))
        self.visual = nn.Linear(visual_channels, channels)
        self.embedding = nn.Sequential(nn.Linear(channels, channels), nn.GELU(),
                                       nn.Linear(channels, channels))
        self.blocks = nn.ModuleList(ExpertBlock(channels) for _ in range(4))
        self.router = nn.Sequential(nn.Linear(channels, channels // 2), nn.GELU(),
                                    nn.Linear(channels // 2, len(self.blocks)))
        self.output = nn.Linear(channels, channels)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.register_buffer("frequencies", 2.0 ** torch.arange(8))

    def _visual_prior(self, points, sampled):
        neighbors = knn_points(points[None], points[None], K=min(16, len(points))).idx[0]
        local = points[neighbors] - points[:, None]
        center = points[:, None].expand_as(local)
        geometry = self.graph(torch.cat((center, local), dim=-1)).amax(dim=1)
        return self.embedding(geometry * self.visual(sampled))

    def _position(self, coordinates, channels):
        angles = coordinates[:, :, None] * self.frequencies
        encoded = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(1)
        return F.pad(encoded, (0, channels - encoded.size(1)))

    def forward(self, coarse, scans, image_features):
        features = coarse.F.clone()
        probabilities, assignments = [], []
        for scan, fmap, rows in zip(scans, image_features, coarse.decomposition_permutations):
            points = scan["points"]
            grid, visible = project(points, scan["camera"])
            indices = visible.nonzero(as_tuple=True)[0]
            if not len(indices):
                continue
            if len(indices) > 2048:
                indices = indices[torch.randperm(len(indices), device=indices.device)[:2048]]
            prior = self._visual_prior(points[indices], sample_features(fmap, grid[indices]))

            original = coarse.F[rows]
            coords = coarse.C[rows, 1:].to(original.dtype) * self.voxel_size
            current = original + self._position(coords, original.size(1))
            probability = self.router(original).softmax(dim=-1)
            weights, routed = probability.topk(2, dim=-1)
            combined = torch.zeros_like(current)
            for depth, block in enumerate(self.blocks):
                current = block(current, prior)
                weight = (weights * (routed == depth)).sum(dim=1, keepdim=True)
                combined = combined + weight * current
            features[rows] = original + 0.5 * self.output(combined)
            probabilities.append(probability)
            assignments.append(F.one_hot(routed, len(self.blocks)).float().mean(dim=1))

        balance = coarse.F.sum() * 0
        if probabilities:
            load = torch.cat(assignments).mean(dim=0)
            importance = torch.cat(probabilities).mean(dim=0)
            balance = len(self.blocks) * (load * importance).sum()
        return ME.SparseTensor(
            features, coordinate_map_key=coarse.coordinate_map_key,
            coordinate_manager=coarse.coordinate_manager,
        ), balance
