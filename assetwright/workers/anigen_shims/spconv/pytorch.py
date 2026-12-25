"""The two spconv classes AniGen uses, in plain PyTorch.

The published spconv wheels have no kernels for RTX 50-series GPUs. Only convolutions that keep the
same set of voxels (stride 1, "submanifold") are needed to generate a model.
"""
import torch
from torch import nn


class ConvAlgo:
    Native, MaskImplicitGemm = "native", "implicit"


class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size, grid=None, voxel_num=None,
                 indice_dict=None, benchmark=False, **_):
        self._features, self._indices = features, indices
        self.spatial_shape = [int(s) for s in spatial_shape]
        self.batch_size, self.grid, self.voxel_num = batch_size, grid, voxel_num
        self.indice_dict = {} if indice_dict is None else indice_dict
        self.benchmark, self.benchmark_record = benchmark, {}
        self.thrust_allocator = self._timer = self.force_algo = self.int8_scale = None

    features = property(lambda s: s._features, lambda s, v: setattr(s, "_features", v))

    @property
    def indices(self):
        return self._indices

    @indices.setter
    def indices(self, value):
        self._indices = value
        self.indice_dict = {}  # cached neighbours belong to the old voxels

    def replace_feature(self, features):
        return SparseConvTensor(features, self.indices, self.spatial_shape, self.batch_size, self.grid,
                                self.voxel_num, self.indice_dict)


def neighbours(indices: torch.Tensor, kernel: int) -> torch.Tensor:
    """[kernel^3, N]: which voxel sits at each offset, or N where there is none."""
    c = indices.long()
    pad = kernel // 2
    size = c.max(0).values + 1 + 2 * pad
    code = lambda v: ((v[:, 0] * size[1] + v[:, 1] + pad) * size[2] + v[:, 2] + pad) * size[3] + v[:, 3] + pad
    order_codes, order = code(c).sort()
    count, found = len(c), []
    for i in range(kernel):
        for j in range(kernel):
            for k in range(kernel):
                want = code(c + torch.tensor([0, i - pad, j - pad, k - pad], device=c.device))
                at = torch.searchsorted(order_codes, want).clamp_max(count - 1)
                found.append(torch.where(order_codes[at] == want, order[at], count))
    return torch.stack(found)


class SubMConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, bias=True, indice_key=None,
                 algo=None, **_):
        super().__init__()
        assert isinstance(kernel_size, int) and dilation == 1
        self.in_channels, self.out_channels, self.kernel = in_channels, out_channels, kernel_size
        self.weight = nn.Parameter(torch.zeros(out_channels, *[kernel_size] * 3, in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        feats, kernel = x.features, self.kernel
        if kernel == 1:  # spconv reads these weights as (in, out), and models are trained that way
            out = feats @ self.weight.reshape(self.in_channels, self.out_channels)
            return x.replace_feature(out if self.bias is None else out + self.bias)
        weight = self.weight.reshape(self.out_channels, -1, self.in_channels)
        key = ("same", kernel, len(feats))
        if key not in x.indice_dict:
            x.indice_dict[key] = neighbours(x.indices, kernel)
        table = x.indice_dict[key]
        out = feats.new_zeros(len(feats), self.out_channels)
        for offset in range(len(table)):
            here = (table[offset] < len(feats)).nonzero()[:, 0]
            if len(here):
                out.index_add_(0, here, feats[table[offset][here]] @ weight[:, offset].T)
        if self.bias is not None:
            out = out + self.bias
        return x.replace_feature(out)


class SparseConv3d(nn.Module):
    def __init__(self, *_, **__):
        raise NotImplementedError("strided sparse convolution is not needed to generate a model")


SparseInverseConv3d = SparseConv3d
