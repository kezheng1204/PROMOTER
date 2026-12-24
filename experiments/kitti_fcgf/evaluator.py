from operator import gt, lt

import torch

from vfmunsupreg.modules.sc2pcr.SC2_PCR import rigid_transform, transform

from .teacher import nearest


BEST_METRICS = {"IR": gt, "FMR": gt, "RMSE": lt}


def alignment_error(points, estimate, truth):
    # The reported RMSE is the mean Euclidean distance between the two transformed point sets.
    return (transform(points, estimate) - transform(points, truth)).norm(dim=1).mean()


def inliers(source, target, truth):
    return (transform(source, truth) - target).norm(dim=1) < 0.3


def registration_success(estimate, truth):
    rotation = (estimate[:3, :3].T @ truth[:3, :3]).trace()
    angle = torch.rad2deg(((rotation - 1) / 2).clamp(-1, 1).acos())
    translation = (estimate[:3, 3] - truth[:3, 3]).norm()
    return (angle < 5) & (translation < 2)


@torch.no_grad()
def student_metrics(source, target, source_desc, target_desc, truth, rng):
    matched_source = source
    if len(source) > 5000:
        source_ids = torch.randperm(len(source), device=source.device, generator=rng)[:5000]
        target_ids = torch.randperm(len(target), device=target.device, generator=rng)[:5000]
        matched_source, source_desc = source[source_ids], source_desc[source_ids]
        target, target_desc = target[target_ids], target_desc[target_ids]

    _, indices = nearest(source_desc, target_desc)
    matched_target = target[indices]
    weights = matched_source.new_ones((1, len(matched_source)))
    estimate = rigid_transform(matched_source[None], matched_target[None], weights)[0]
    ir = inliers(matched_source, matched_target, truth).float().mean()
    values = torch.stack((ir, (ir > 0.05).float(), alignment_error(source, estimate, truth)))
    return dict(zip(BEST_METRICS, values.tolist()))


@torch.no_grad()
def teacher_metrics(source, target, pairs, estimate, truth):
    metrics = {"Teacher Coverage": float(len(pairs) > 0), "Teacher #IN": 0.0, "Teacher RR": 0.0}
    if estimate is None:
        return metrics
    metrics["Teacher RR"] = float(registration_success(estimate, truth))
    if len(pairs):
        first, second = pairs.unbind(dim=1)
        source, target = source[first], target[second]
        count = float(inliers(source, target, truth).sum())
        metrics.update({
            "Teacher IR": count / len(pairs),
            "Teacher #IN": count,
            "Teacher RMSE": alignment_error(source, estimate, truth).item(),
        })
    return metrics
