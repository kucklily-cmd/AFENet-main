import torch
import torch.nn as nn
import torch.nn.functional as F

import timm

import numbers

from einops import rearrange

try:
    from .AFSIM import AFSIModule
except ImportError:
    try:
        from afeseg.models.AFSIM import AFSIModule
    except ImportError:
        from AFENet.model.AFSIM import AFSIModule
from safetensors.torch import load_file


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class ReLUConvBN(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
        super(ReLUConvBN, self).__init__()
        self.op = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(C_in, C_out, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(C_out, affine=affine))

    def forward(self, x):
        return self.op(x)


class ReLUConv(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
        super(ReLUConv, self).__init__()
        self.op = nn.Sequential(
            nn.Conv2d(C_in, C_out, kernel_size, stride=stride, padding=padding, bias=False),
            nn.ReLU(inplace=False))

    def forward(self, x):
        return self.op(x)


class DilConv(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, stride, padding, dilation, affine=True):
        super(DilConv, self).__init__()
        self.op = nn.Sequential(
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation,
                      groups=C_in, bias=False),
            nn.Conv2d(C_in, C_out, kernel_size=1, padding=0, bias=False), )

    def forward(self, x):
        return self.op(x)


class SepConv(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
        super(SepConv, self).__init__()
        self.op = nn.Sequential(
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=stride, padding=padding, groups=C_in, bias=False),
            nn.Conv2d(C_in, C_in, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=False),
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=1, padding=padding, groups=C_in, bias=False),
            nn.Conv2d(C_in, C_out, kernel_size=1, padding=0, bias=False), )

    def forward(self, x):
        return self.op(x)


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x):
        x = self.dwconv(x)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class LocalBranch(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(LocalBranch, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, 1, 1)

        # Branch 1: 3x1 convolution with BN and ReLU
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, (3, 1), padding=(1, 0)),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        # Branch 2: 51 convolution with BN and ReLU
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, (5, 1), padding=(2, 0)),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        # Depthwise 3x3 convolution
        self.dwconv3x3 = nn.Conv2d(in_channels, out_channels, (3, 3), padding=1, groups=out_channels)

    def forward(self, x):
        # Pass input through each branch
        x = self.conv1(x)
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out = out1 + out2
        # Apply depthwise convolution
        out = self.dwconv3x3(out)
        return out + x


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d,
                 bias=False):
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels),
            nn.ReLU6()
        )


class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, bias=False):
        super(Conv, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2)
        )


# Spatial Conv Module
class SCModule(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv_spatial = nn.Conv2d(dim, dim, 7, stride=1, padding=9, groups=dim, dilation=3)
        self.conv1 = nn.Conv2d(dim, dim // 2, 1)
        self.conv2 = nn.Conv2d(dim, dim // 2, 1)

    def forward(self, x):
        attn1 = self.conv0(x)
        attn2 = self.conv_spatial(attn1)
        attn1 = self.conv1(attn1)
        attn2 = self.conv2(attn2)
        return attn1, attn2


# Selective feature Fusion Module
class SFFModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv_squeeze = nn.Conv2d(2, 2, 7, padding=3)
        self.conv3 = nn.Conv2d(dim // 2, dim, 1)

    def forward(self, high_feature, low_feature, x):
        out = torch.cat([high_feature, low_feature], dim=1)
        avg_attn = torch.mean(out, dim=1, keepdim=True)

        max_attn, _ = torch.max(out, dim=1, keepdim=True)

        agg = torch.cat([avg_attn, max_attn], dim=1)

        sig = self.conv_squeeze(agg)

        sig = sig.sigmoid()

        out = high_feature * sig[:, 0, :, :].unsqueeze(1) + low_feature * sig[:, 1, :, :].unsqueeze(1)
        out = self.conv3(out)
        result = x * out

        return result


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class HyperGraphConvBranch(nn.Module):
    """
    HGB-style branch: build one kNN hyperedge per pooled spatial token and
    aggregate features through vertex-to-hyperedge and hyperedge-to-vertex steps.
    """
    def __init__(self, dim, hidden_dim=32, k=30, pool_size=32, bias=False):
        super(HyperGraphConvBranch, self).__init__()
        self.k = k
        self.pool_size = pool_size
        self.input_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, dim, bias=bias)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x):
        b, c, h, w = x.shape
        graph_h = min(h, self.pool_size)
        graph_w = min(w, self.pool_size)
        graph_x = x
        if graph_h != h or graph_w != w:
            graph_x = F.adaptive_avg_pool2d(x, output_size=(graph_h, graph_w))

        knn_tokens = graph_x.flatten(2).transpose(1, 2).contiguous()
        tokens = self.input_proj(knn_tokens)
        tokens = self.norm(tokens)
        tokens = F.gelu(tokens)
        tokens = self.hypergraph_propagate(tokens, knn_tokens)
        tokens = self.output_proj(tokens)
        tokens = self.out_norm(tokens)

        out = tokens.transpose(1, 2).contiguous().view(b, c, graph_h, graph_w)
        if graph_h != h or graph_w != w:
            out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)
        return out

    def hypergraph_propagate(self, tokens, knn_tokens):
        outs = []
        for token, knn_token in zip(tokens, knn_tokens):
            incidence = self.build_knn_incidence(knn_token)
            edge_degree = incidence.sum(dim=0, keepdim=True).clamp_min(1.0)
            vertex_degree = incidence.sum(dim=1, keepdim=True).clamp_min(1.0)

            edge_feature = incidence.transpose(0, 1).matmul(token) / edge_degree.transpose(0, 1)
            vertex_feature = incidence.matmul(edge_feature) / vertex_degree
            outs.append(vertex_feature)
        return torch.stack(outs, dim=0)

    def build_knn_incidence(self, x):
        with torch.no_grad():
            x = F.normalize(x.detach(), dim=-1)
            num_nodes = x.shape[0]
            k = min(self.k, num_nodes)
            affinity = x.matmul(x.transpose(0, 1))
            knn_index = affinity.topk(k=k, dim=-1, largest=True).indices
            incidence = x.new_zeros(num_nodes, num_nodes)
            edge_index = torch.arange(num_nodes, device=x.device).repeat_interleave(k)
            vertex_index = knn_index.reshape(-1)
            incidence[vertex_index, edge_index] = 1.0
        return incidence


class FrequencyGuidedGraphAttention(nn.Module):
    """
    Frequency-guided region graph attention for AFEB.
    It uses AFENet's high/low frequency and spatial split as topology cues, so
    non-local messages prefer semantically similar regions while remaining
    sensitive to boundary/detail responses.
    """
    def __init__(self, dim, num_heads=4, k=12, pool_size=24, spatial_lambda=0.12,
                 dropout=0.0, bias=False, knn_chunk_size=256):
        super(FrequencyGuidedGraphAttention, self).__init__()
        assert dim % num_heads == 0, 'dim must be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.k = k
        self.pool_size = pool_size
        self.spatial_lambda = spatial_lambda
        self.knn_chunk_size = knn_chunk_size

        self.value_proj = ConvBNReLU(dim, dim, kernel_size=1, bias=bias)
        self.topology_proj = ConvBNReLU(dim * 2, dim, kernel_size=1, bias=bias)
        self.token_norm = nn.LayerNorm(dim)
        self.topology_norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim, bias=bias)
        self.k_proj = nn.Linear(dim, dim, bias=bias)
        self.v = nn.Linear(dim, dim, bias=bias)
        self.out_proj = nn.Linear(dim, dim, bias=bias)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2, bias=bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim, bias=bias),
        )
        self.dropout = nn.Dropout(dropout)
        self.map_proj = nn.Sequential(
            ConvBNReLU(dim, dim, kernel_size=3, bias=bias),
            Conv(dim, dim, kernel_size=1, bias=bias)
        )
        self.graph_gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        self.detail_gate = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        nn.init.constant_(self.graph_gate[0].bias, -2.0)
        nn.init.constant_(self.detail_gate[0].weight, 0)
        nn.init.constant_(self.detail_gate[0].bias, 0)

    def forward(self, x, freq_high, freq_low, spatial_high, spatial_low):
        b, c, h, w = x.shape
        detail = torch.cat([
            torch.abs(freq_high - freq_low),
            torch.abs(spatial_high - spatial_low)
        ], dim=1)
        value_map = self.value_proj(x)
        topology_map = self.topology_proj(torch.cat([x, detail], dim=1))

        graph_h = min(h, self.pool_size)
        graph_w = min(w, self.pool_size)
        if graph_h != h or graph_w != w:
            value_map = F.adaptive_avg_pool2d(value_map, output_size=(graph_h, graph_w))
            topology_map = F.adaptive_avg_pool2d(topology_map, output_size=(graph_h, graph_w))

        tokens = value_map.flatten(2).transpose(1, 2).contiguous()
        topology_tokens = topology_map.flatten(2).transpose(1, 2).contiguous()
        coord = self.build_coord(graph_h, graph_w, x.device, x.dtype)
        neighbor_index = self.build_knn_index(topology_tokens, coord)

        graph_tokens = self.graph_attention(tokens, topology_tokens, neighbor_index) - tokens
        graph_map = graph_tokens.transpose(1, 2).contiguous().view(b, c, graph_h, graph_w)
        if graph_h != h or graph_w != w:
            graph_map = F.interpolate(graph_map, size=(h, w), mode='bilinear', align_corners=False)
        graph_map = self.map_proj(graph_map)
        gate = self.graph_gate(torch.cat([x, graph_map], dim=1)) * self.detail_gate(detail)
        return gate * graph_map

    def graph_attention(self, tokens, topology_tokens, neighbor_index):
        b, n, c = tokens.shape
        token_norm = self.token_norm(tokens)
        topology_norm = self.topology_norm(topology_tokens)
        q = self.q(token_norm).view(b, n, self.num_heads, self.head_dim).unsqueeze(2)
        k = self.k_proj(topology_norm).view(b, n, self.num_heads, self.head_dim)
        v = self.v(token_norm).view(b, n, self.num_heads, self.head_dim)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        k_j = self.gather_neighbors(k, neighbor_index)
        v_j = self.gather_neighbors(v, neighbor_index)
        score = (q * k_j).sum(dim=-1) * self.scale
        alpha = score.softmax(dim=2).unsqueeze(-1)
        message = (alpha * v_j).sum(dim=2).reshape(b, n, c)
        tokens = tokens + self.dropout(self.out_proj(message))
        tokens = tokens + self.dropout(self.ffn(self.ffn_norm(tokens)))
        return tokens

    def build_knn_index(self, tokens, coord):
        with torch.no_grad():
            tokens = F.normalize(tokens.detach().float(), dim=-1)
            coord = coord.to(device=tokens.device, dtype=torch.float32)
            b, num_nodes, _ = tokens.shape
            k = min(self.k, max(num_nodes - 1, 1))
            dist = torch.cdist(coord, coord, p=2).pow(2).unsqueeze(0)
            knn_chunks = []
            for start in range(0, num_nodes, self.knn_chunk_size):
                end = min(start + self.knn_chunk_size, num_nodes)
                affinity = tokens[:, start:end, :].matmul(tokens.transpose(1, 2))
                affinity = affinity - self.spatial_lambda * dist[:, start:end, :]
                if num_nodes > 1:
                    row_index = torch.arange(start, end, device=tokens.device).view(1, -1, 1)
                    col_index = torch.arange(num_nodes, device=tokens.device).view(1, 1, -1)
                    affinity = affinity.masked_fill(row_index == col_index, torch.finfo(affinity.dtype).min)
                knn_chunks.append(affinity.topk(k=k, dim=-1, largest=True).indices)
            knn_index = torch.cat(knn_chunks, dim=1)
            diagonal = torch.arange(num_nodes, device=tokens.device).view(1, num_nodes, 1).expand(b, -1, -1)
            return torch.cat([diagonal, knn_index], dim=-1)

    @staticmethod
    def gather_neighbors(x, neighbor_index):
        b = x.shape[0]
        batch_index = torch.arange(b, device=x.device).view(b, 1, 1)
        return x[batch_index, neighbor_index]

    @staticmethod
    def build_coord(graph_h, graph_w, device, dtype):
        y = torch.linspace(-1.0, 1.0, graph_h, device=device, dtype=dtype)
        x = torch.linspace(-1.0, 1.0, graph_w, device=device, dtype=dtype)
        try:
            yy, xx = torch.meshgrid(y, x, indexing='ij')
        except TypeError:
            yy, xx = torch.meshgrid(y, x)
        return torch.stack([yy, xx], dim=-1).view(graph_h * graph_w, 2)


class BoundaryAwareGraphConv2d(nn.Module):
    """
    Pooled dynamic graph convolution for decoder skip fusion.
    The topology can be biased by decoder/encoder mismatch, which is useful for
    remote-sensing boundaries, thin roads, cars, and roof edges.
    """
    def __init__(self, dim, k=12, pool_size=32, hidden_ratio=2, spatial_lambda=0.10,
                 knn_chunk_size=256, bias=False):
        super(BoundaryAwareGraphConv2d, self).__init__()
        self.k = k
        self.pool_size = pool_size
        self.spatial_lambda = spatial_lambda
        self.knn_chunk_size = knn_chunk_size
        hidden_dim = dim * hidden_ratio
        self.pre = ConvBNReLU(dim, hidden_dim, kernel_size=1, bias=bias)
        self.detail_proj = ConvBNReLU(dim, hidden_dim, kernel_size=1, bias=bias)
        self.graph_proj = ConvBNReLU(hidden_dim * 2, hidden_dim, kernel_size=1, bias=bias)
        self.post = ConvBNReLU(hidden_dim, dim, kernel_size=1, bias=bias)
        self.shortcut = Conv(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x, detail=None):
        shortcut = self.shortcut(x)
        b, _, h, w = x.shape
        graph_h = min(h, self.pool_size)
        graph_w = min(w, self.pool_size)
        graph_x = F.adaptive_avg_pool2d(x, output_size=(graph_h, graph_w)) if (graph_h != h or graph_w != w) else x
        graph_x = self.pre(graph_x)

        topology_x = graph_x
        if detail is not None:
            detail_x = F.adaptive_avg_pool2d(detail, output_size=(graph_h, graph_w)) \
                if (graph_h != h or graph_w != w) else detail
            topology_x = topology_x + self.detail_proj(detail_x)

        tokens = graph_x.flatten(2).transpose(1, 2).contiguous()
        topology_tokens = topology_x.flatten(2).transpose(1, 2).contiguous()
        coord = FrequencyGuidedGraphAttention.build_coord(graph_h, graph_w, x.device, x.dtype)
        neighbor_index = self.build_knn_index(topology_tokens, coord)
        neighbor_tokens = FrequencyGuidedGraphAttention.gather_neighbors(tokens, neighbor_index)
        center_tokens = tokens.unsqueeze(2)
        rel_tokens = (neighbor_tokens - center_tokens).max(dim=2).values

        graph_tokens = torch.cat([tokens, rel_tokens], dim=-1)
        graph_map = graph_tokens.transpose(1, 2).contiguous().view(b, -1, graph_h, graph_w)
        graph_map = self.graph_proj(graph_map)
        graph_map = self.post(graph_map)
        if graph_h != h or graph_w != w:
            graph_map = F.interpolate(graph_map, size=(h, w), mode='bilinear', align_corners=False)
        return shortcut + graph_map

    def build_knn_index(self, tokens, coord):
        with torch.no_grad():
            tokens = F.normalize(tokens.detach().float(), dim=-1)
            coord = coord.to(device=tokens.device, dtype=torch.float32)
            b, num_nodes, _ = tokens.shape
            k = min(self.k, max(num_nodes - 1, 1))
            dist = torch.cdist(coord, coord, p=2).pow(2).unsqueeze(0)
            knn_chunks = []
            for start in range(0, num_nodes, self.knn_chunk_size):
                end = min(start + self.knn_chunk_size, num_nodes)
                affinity = tokens[:, start:end, :].matmul(tokens.transpose(1, 2))
                affinity = affinity - self.spatial_lambda * dist[:, start:end, :]
                if num_nodes > 1:
                    row_index = torch.arange(start, end, device=tokens.device).view(1, -1, 1)
                    col_index = torch.arange(num_nodes, device=tokens.device).view(1, 1, -1)
                    affinity = affinity.masked_fill(row_index == col_index, torch.finfo(affinity.dtype).min)
                knn_chunks.append(affinity.topk(k=k, dim=-1, largest=True).indices)
            knn_index = torch.cat(knn_chunks, dim=1)
            diagonal = torch.arange(num_nodes, device=tokens.device).view(1, num_nodes, 1).expand(b, -1, -1)
            return torch.cat([diagonal, knn_index], dim=-1)


class SpatialAttentionRefine(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttentionRefine, self).__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * attn


class RemoteSensingGraphSkipFusion(nn.Module):
    """
    Boundary-aware graph skip fusion. Decoder and encoder features are first
    aligned, then a detail-guided graph convolution refines the fused map.
    """
    def __init__(self, dim, k=12, pool_size=32, bias=False):
        super(RemoteSensingGraphSkipFusion, self).__init__()
        self.base_reduce = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.detail_proj = ConvBNReLU(dim, dim, kernel_size=3, bias=bias)
        self.graph = BoundaryAwareGraphConv2d(dim, k=k, pool_size=pool_size, bias=bias)
        self.spatial_refine = SpatialAttentionRefine(kernel_size=7)
        self.out_proj = Conv(dim, dim, kernel_size=1, bias=bias)
        self.gate = nn.Sequential(
            nn.Conv2d(dim * 3, dim, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        self.graph_scale = nn.Parameter(torch.tensor(0.05))
        nn.init.kaiming_normal_(self.base_reduce.weight, a=1)
        if self.base_reduce.bias is not None:
            nn.init.constant_(self.base_reduce.bias, 0)
        nn.init.constant_(self.gate[0].bias, -2.5)

    def forward(self, x, y):
        assert x.shape == y.shape, 'Skip fusion expects encoder and decoder features with the same shape'
        fused = self.base_reduce(torch.cat([x, y], dim=1))
        detail = self.detail_proj(torch.abs(x - y))
        refined = self.graph(fused, detail) - fused
        refined = self.spatial_refine(refined)
        refined = self.out_proj(refined)
        gate = self.gate(torch.cat([fused, refined, detail], dim=1))
        return fused + self.graph_scale * gate * refined


class BoundaryHead(nn.Module):
    def __init__(self, in_channels, mid_channels=None):
        super(BoundaryHead, self).__init__()
        mid_channels = mid_channels or max(16, in_channels // 2)
        self.head = nn.Sequential(
            ConvBNReLU(in_channels, mid_channels, kernel_size=3),
            nn.Dropout2d(p=0.1, inplace=True),
            Conv(mid_channels, 1, kernel_size=1)
        )

    def forward(self, x):
        return self.head(x)


## Adaptive Frequency Enhancement Block (AFEB)
class AFEBlock(nn.Module):
    """
    AFEBlock integrates Adaptive Frequency and Spatial feature Interaction Module (AFSIM)
    with Spatial Conv Module (SCM) and Selective Feature Fusion Module (SFFModule) to enhance
    feature representation by combining high and low frequency features.
    """
    def __init__(self, dim, num_heads, bias, in_dim=3, use_hgb=False, hgb_k=30, hgb_pool_size=32,
                 use_fg_graph=True, fg_graph_k=12, fg_graph_pool_size=24):
        super(AFEBlock, self).__init__()
        self.AFSIM = AFSIModule(dim, num_heads, bias, in_dim)
        self.SCM = SCModule(dim)
        self.fusion = SFFModule(dim)
        self.use_hgb = use_hgb
        if self.use_hgb:
            self.hgb = HyperGraphConvBranch(dim, k=hgb_k, pool_size=hgb_pool_size, bias=bias)
            self.hgb_proj = nn.Conv2d(dim, dim, 1, bias=bias)
            self.hgb_scale = nn.Parameter(torch.tensor(0.1))
        self.use_fg_graph = use_fg_graph
        if self.use_fg_graph:
            self.fg_graph = FrequencyGuidedGraphAttention(dim, num_heads=num_heads, k=fg_graph_k,
                                                          pool_size=fg_graph_pool_size, bias=bias)
            self.fg_graph_scale = nn.Parameter(torch.tensor(0.05))
        self.proj_1 = nn.Conv2d(dim, dim, 1)
        self.proj_2 = nn.Conv2d(dim, dim, 1)
        self.activation = nn.GELU()

    def forward(self, image, x):
        _, _, H, W = x.size()
        image = F.interpolate(image, (H, W), mode='bilinear')
        shortcut = x.clone()

        x = self.proj_1(x)
        x = self.activation(x)
        s_high, s_low = self.SCM(x)

        high_feature, low_feature = self.AFSIM(s_high, s_low, image, x)
        out = self.fusion(high_feature, low_feature, x)

        afe_branch = self.proj_2(out)
        if self.use_hgb:
            hgb_branch = self.hgb_proj(self.hgb(x))
            result = shortcut + afe_branch + self.hgb_scale * hgb_branch
        else:
            result = shortcut + afe_branch
        if self.use_fg_graph:
            graph_branch = self.fg_graph(x, high_feature, low_feature, s_high, s_low)
            result = result + self.fg_graph_scale * graph_branch

        return result


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out


## Transformer Block
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


class Decoder(nn.Module):
    """
    Decoder module that reconstructs the feature maps from the encoded features.
    It uses AFEBlocks to enhance features at different levels and TransformerBlocks
    for further feature refinement.
    """
    def __init__(self,
                 encoder_channels=(64, 128, 256, 512),
                 decode_channels=64,
                 dropout=0.1,
                 ffn_expansion_factor=2.66,
                 bias=False,
                 decoder=True,
                 heads=[1, 2, 4, 8],
                 num_blocks=[4, 6, 6, 8],
                 LayerNorm_type='WithBias',
                 num_classes=6,
                 use_hgb=False,
                 hgb_k=30,
                 hgb_pool_size=32,
                 use_fg_graph=True,
                 fg_graph_k=12,
                 fg_graph_pool_size=24,
                 use_fg_graph_highres=False,
                 use_skip_graph=True,
                 use_skip_graph_highres=False,
                 skip_graph_k=12,
                 skip_graph_pool_size=32,
                 use_boundary_head=False,
                 ):
        super(Decoder, self).__init__()
        self.decoder = decoder
        self.use_skip_graph = use_skip_graph
        self.use_skip_graph_highres = use_skip_graph_highres
        self.use_boundary_head = use_boundary_head
        if self.decoder:
            self.AFEB1 = AFEBlock(decode_channels * 2 ** 3, num_heads=heads[2], bias=bias,
                                  use_hgb=use_hgb, hgb_k=hgb_k, hgb_pool_size=hgb_pool_size,
                                  use_fg_graph=use_fg_graph, fg_graph_k=fg_graph_k,
                                  fg_graph_pool_size=fg_graph_pool_size)
            self.AFEB2 = AFEBlock(decode_channels * 2 ** 2, num_heads=heads[2], bias=bias,
                                  use_hgb=use_hgb, hgb_k=hgb_k, hgb_pool_size=hgb_pool_size,
                                  use_fg_graph=use_fg_graph, fg_graph_k=fg_graph_k,
                                  fg_graph_pool_size=fg_graph_pool_size)
            self.AFEB3 = AFEBlock(decode_channels * 2 ** 1, num_heads=heads[2], bias=bias,
                                  use_hgb=use_hgb, hgb_k=hgb_k, hgb_pool_size=hgb_pool_size,
                                  use_fg_graph=use_fg_graph and use_fg_graph_highres, fg_graph_k=fg_graph_k,
                                  fg_graph_pool_size=fg_graph_pool_size)

        self.up4 = nn.Conv2d(decode_channels * 2 ** 3, decode_channels * 2 ** 2, 1)
        self.up3 = nn.Conv2d(decode_channels * 2 ** 2, decode_channels * 2 ** 1, 1)
        self.up2 = nn.Conv2d(decode_channels * 2 ** 1, decode_channels * 2 ** 0, 1)

        if self.use_skip_graph:
            self.skip_fusion3 = RemoteSensingGraphSkipFusion(int(decode_channels * 2 ** 2),
                                                             k=skip_graph_k, pool_size=skip_graph_pool_size,
                                                             bias=bias)
            self.skip_fusion2 = RemoteSensingGraphSkipFusion(int(decode_channels * 2 ** 1),
                                                             k=skip_graph_k, pool_size=skip_graph_pool_size,
                                                             bias=bias)
            if self.use_skip_graph_highres:
                self.skip_fusion1 = RemoteSensingGraphSkipFusion(int(decode_channels * 2 ** 0),
                                                                 k=skip_graph_k, pool_size=skip_graph_pool_size,
                                                                 bias=bias)
            else:
                self.reduce_level1 = nn.Conv2d(int(decode_channels * 2 ** 1), int(decode_channels * 2 ** 0),
                                               kernel_size=1, bias=bias)
        else:
            self.reduce_level3 = nn.Conv2d(int(decode_channels * 2 ** 3), int(decode_channels * 2 ** 2),
                                           kernel_size=1, bias=bias)
            self.reduce_level2 = nn.Conv2d(int(decode_channels * 2 ** 2), int(decode_channels * 2 ** 1),
                                           kernel_size=1, bias=bias)
            self.reduce_level1 = nn.Conv2d(int(decode_channels * 2 ** 1), int(decode_channels * 2 ** 0),
                                           kernel_size=1, bias=bias)

        self.TB1 = nn.Sequential(*[
            TransformerBlock(dim=int(decode_channels * 2 ** 2), num_heads=heads[2],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])
        self.TB2 = nn.Sequential(*[
            TransformerBlock(dim=int(decode_channels * 2 ** 1), num_heads=heads[1],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])
        self.TB3 = nn.Sequential(*[
            TransformerBlock(dim=int(decode_channels * 1), num_heads=heads[0],
                             ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.segmentation_head = nn.Sequential(ConvBNReLU(decode_channels, decode_channels),
                                               nn.Dropout2d(p=dropout, inplace=True),
                                               Conv(decode_channels, num_classes, kernel_size=1))
        if self.use_boundary_head:
            self.boundary_head = BoundaryHead(decode_channels)
        self.init_weight()

    def forward(self, x, res1, res2, res3, res4, h, w):

        # AFEB1
        inp_dec_level4 = self.AFEB1(x, res4)
        inp_dec_level4 = self.up4(inp_dec_level4)
        inp_dec_level3 = F.interpolate(inp_dec_level4, scale_factor=2, mode='bilinear', align_corners=False)
        if self.use_skip_graph:
            inp_dec_level3 = self.skip_fusion3(inp_dec_level3, res3)
        else:
            inp_dec_level3 = torch.cat([inp_dec_level3, res3], 1)
            inp_dec_level3 = self.reduce_level3(inp_dec_level3)
        # TB1
        inp_dec_level3 = self.TB1(inp_dec_level3)
        # AFEB2
        out_dec_level3 = self.AFEB2(x, inp_dec_level3)
        out_dec_level3 = self.up3(out_dec_level3)
        inp_dec_level2 = F.interpolate(out_dec_level3, scale_factor=2, mode='bilinear', align_corners=False)
        if self.use_skip_graph:
            inp_dec_level2 = self.skip_fusion2(inp_dec_level2, res2)
        else:
            inp_dec_level2 = torch.cat([inp_dec_level2, res2], 1)
            inp_dec_level2 = self.reduce_level2(inp_dec_level2)
        # TB2
        inp_dec_level2 = self.TB2(inp_dec_level2)
        # AFEB3
        out_dec_level2 = self.AFEB3(x, inp_dec_level2)
        out_dec_level2 = self.up2(out_dec_level2)
        inp_dec_level1 = F.interpolate(out_dec_level2, scale_factor=2, mode='bilinear', align_corners=False)
        if self.use_skip_graph and self.use_skip_graph_highres:
            inp_dec_level1 = self.skip_fusion1(inp_dec_level1, res1)
        else:
            inp_dec_level1 = torch.cat([inp_dec_level1, res1], 1)
            inp_dec_level1 = self.reduce_level1(inp_dec_level1)
        # TB3
        out = self.TB3(inp_dec_level1)
        # out = self.fre4(x, inp_dec_level1)

        # out = self.decoder_level1(out)
        boundary = None
        if self.use_boundary_head:
            boundary = self.boundary_head(out)
            boundary = F.interpolate(boundary, size=(h, w), mode='bilinear', align_corners=False)
        out = self.segmentation_head(out)
        out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)

        if self.use_boundary_head and self.training:
            return out, boundary
        return out

    def init_weight(self):
        for m in self.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class AFENet(nn.Module):
    def __init__(self,
                 decode_channels=64,
                 dropout=0.1,
                 backbone_name='swsl_resnet18',
                 pretrained=True,
                 num_classes=6,
                 use_hgb=False,
                 hgb_k=30,
                 hgb_pool_size=32,
                 use_fg_graph=True,
                 fg_graph_k=12,
                 fg_graph_pool_size=24,
                 use_fg_graph_highres=False,
                 use_skip_graph=True,
                 use_skip_graph_highres=False,
                 skip_graph_k=12,
                 skip_graph_pool_size=32,
                 use_boundary_head=False,
                 ):
        super().__init__()

        self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32,
                                          out_indices=(1, 2, 3, 4), pretrained=False)
        

        state_dict = load_file('/root/autodl-tmp/model.safetensors')
        self.backbone.load_state_dict(state_dict, strict=False)
        encoder_channels = self.backbone.feature_info.channels()

        self.decoder = Decoder(encoder_channels, decode_channels, dropout, num_classes=num_classes,
                               use_hgb=use_hgb, hgb_k=hgb_k, hgb_pool_size=hgb_pool_size,
                               use_fg_graph=use_fg_graph, fg_graph_k=fg_graph_k,
                               fg_graph_pool_size=fg_graph_pool_size,
                               use_fg_graph_highres=use_fg_graph_highres,
                               use_skip_graph=use_skip_graph, use_skip_graph_highres=use_skip_graph_highres,
                               skip_graph_k=skip_graph_k,
                               skip_graph_pool_size=skip_graph_pool_size,
                               use_boundary_head=use_boundary_head)

    def forward(self, x):
        h, w = x.size()[-2:]
        res1, res2, res3, res4 = self.backbone(x)
        if self.training:
            x = self.decoder(x, res1, res2, res3, res4, h, w)
            return x
        else:
            x = self.decoder(x, res1, res2, res3, res4, h, w)
            return x
