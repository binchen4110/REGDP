import torch


def ranks(scores, targets):
    target_scores = scores.gather(1, targets[:, None])
    return 1 + (scores > target_scores).sum(-1) + 0.5 * ((scores == target_scores).sum(-1) - 1)


def metrics(rank):
    r = torch.cat(rank).double()
    return {
        "MRR": (1 / r).mean().item(),
        **{f"Hits@{k}": (r <= k).double().mean().item() for k in (1, 3, 10)},
        "queries": len(r),
    }
