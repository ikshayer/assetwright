"""knn_points and ball_query for one point cloud at a time, returning squared distances like PyTorch3D."""
from collections import namedtuple

import torch

_KNN = namedtuple("KNN", "dists idx knn")


def knn_points(p1, p2, K=1, norm=2, return_nn=False, **_):
    assert p1.shape[0] == p2.shape[0] == 1 and norm == 2
    K_found = min(K, p2.shape[1])
    step = max(1, 40_000_000 // p2.shape[1])
    parts = [torch.cdist(q.float(), p2[0].float()).topk(K_found, largest=False) for q in p1[0].split(step)]
    idx = torch.cat([p.indices for p in parts])
    near = p2[0][idx]
    dists = ((p1[0][:, None] - near) ** 2).sum(-1)
    return _KNN(dists[None], idx[None], near[None] if return_nn else None)


def ball_query(p1, p2, K=500, radius=0.2, return_nn=True, **_):
    dists, idx, near = knn_points(p1, p2, K=K, return_nn=True)
    outside = dists > radius ** 2
    dists, idx = dists.masked_fill(outside, 0), idx.masked_fill(outside, -1)
    if (short := K - idx.shape[-1]) > 0:
        dists = torch.nn.functional.pad(dists, (0, short))
        idx = torch.nn.functional.pad(idx, (0, short), value=-1)
        near = torch.nn.functional.pad(near, (0, 0, 0, short))
    return _KNN(dists, idx, near)
