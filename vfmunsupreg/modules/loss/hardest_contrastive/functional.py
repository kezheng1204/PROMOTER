import torch
from torch.nn import functional as F


def _hardest_negative(anchors, candidates, anchor_ids, sample_ids, positive_keys,
                      target_size, margin, reverse=False):
    with torch.no_grad():
        nearest = torch.cdist(
            anchors, candidates[sample_ids], compute_mode="use_mm_for_euclid_dist"
        ).argmin(dim=1)
        matched_ids = sample_ids[nearest]
        if reverse:
            keys = matched_ids * target_size + anchor_ids
        else:
            keys = anchor_ids * target_size + matched_ids
        locations = torch.searchsorted(positive_keys, keys)
        locations = locations.clamp_max(positive_keys.numel() - 1)
        valid = keys != positive_keys[locations]

    # Recompute only selected distances with gradients, avoiding saved [P, K] tensors.
    distances = ((anchors[valid] - candidates[matched_ids[valid]]).square().sum(1) + 1e-7).sqrt()
    losses = F.relu(margin - distances).square()
    return losses.sum() / max(losses.numel(), 1)


def contrastive_hardest_negative_loss(
    source, target, positive_pairs, pos_thresh, neg_thresh, num_pos, num_hn_samples
):
    """Compute the FCGF contrastive loss with sampled hard negatives and positive-pair masking."""
    pairs = torch.as_tensor(positive_pairs, device=source.device, dtype=torch.long)
    if not pairs.numel():
        zero = (source.sum() + target.sum()) * 0
        return zero, zero

    positive_keys = (pairs[:, 0] * len(target) + pairs[:, 1]).sort().values
    if len(pairs) > num_pos:
        pairs = pairs[torch.randperm(len(pairs), device=source.device)[:num_pos]]
    source_ids, target_ids = pairs.unbind(dim=1)
    source_pos, target_pos = source[source_ids], target[target_ids]
    pos = F.relu((source_pos - target_pos).square().sum(dim=1) - pos_thresh).mean()

    source_samples = torch.randperm(len(source), device=source.device)[:num_hn_samples]
    target_samples = torch.randperm(len(target), device=source.device)[:num_hn_samples]
    neg_st = _hardest_negative(
        source_pos, target, source_ids, target_samples, positive_keys, len(target), neg_thresh,
    )
    neg_ts = _hardest_negative(
        target_pos, source, target_ids, source_samples, positive_keys, len(target), neg_thresh,
        reverse=True,
    )
    return pos, (neg_st + neg_ts) / 2
