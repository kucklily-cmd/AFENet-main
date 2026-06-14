import torch
import torch.nn as nn
import torch.nn.functional as F

import timm

import numbers

from einops import rearrange

try:
    from .AFSIM import AFSIModule
    from .Attention import CrossAttention
except ImportError:
    try:
        from afeseg.models.AFSIM import AFSIModule
        from afeseg.models.Attention import CrossAttention
    except ImportError:
        from AFENet.model.AFSIM import AFSIModule
        from AFENet.model.Attention import CrossAttention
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


class GroupedRGATLayer(nn.Module):
    """
    Relation-grouped graph attention over four modal node types:
    0 freq-high, 1 freq-low, 2 spatial-high, 3 spatial-low.
    Each relation group owns independent attention parameters.
    """
    def __init__(self, dim, num_heads=4, k=8, dropout=0.0, bias=False):
        super(GroupedRGATLayer, self).__init__()
        assert dim % num_heads == 0, 'dim must be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.k = k
        self.groups = [
            [(0, 0), (1, 1), (2, 2), (3, 3)],  # self-loop
            [(0, 1), (1, 0), (2, 3), (3, 2)],  # intra-domain
            [(0, 2), (2, 0), (1, 3), (3, 1)],  # aligned cross-domain
            [(0, 3), (3, 0), (1, 2), (2, 1)],  # complementary cross-domain
        ]
        num_groups = len(self.groups)
        self.q_proj = nn.ModuleList([nn.Linear(dim, dim, bias=bias) for _ in range(num_groups)])
        self.k_proj = nn.ModuleList([nn.Linear(dim, dim, bias=bias) for _ in range(num_groups)])
        self.v_proj = nn.ModuleList([nn.Linear(dim, dim, bias=bias) for _ in range(num_groups)])
        self.out_proj = nn.ModuleList([nn.Linear(dim, dim, bias=bias) for _ in range(num_groups)])
        self.relation_bias = nn.Parameter(torch.zeros(num_groups, num_heads, 1))
        self.group_logits = nn.Parameter(torch.zeros(num_groups))
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, knn_tokens):
        b, num_modalities, n, c = tokens.shape
        assert num_modalities == 4, 'GroupedRGATLayer expects four modal node types'
        out = tokens.new_zeros(tokens.shape)
        counts = tokens.new_zeros(num_modalities)
        group_weights = F.softmax(self.group_logits, dim=0) * len(self.groups)

        for group_idx, pairs in enumerate(self.groups):
            q_all = self.q_proj[group_idx](tokens).view(b, num_modalities, n, self.num_heads, self.head_dim)
            k_all = self.k_proj[group_idx](tokens).view(b, num_modalities, n, self.num_heads, self.head_dim)
            v_all = self.v_proj[group_idx](tokens).view(b, num_modalities, n, self.num_heads, self.head_dim)

            for dst_type, src_type in pairs:
                neighbor_index = self.build_knn_index(knn_tokens[:, dst_type], knn_tokens[:, src_type])
                q_i = q_all[:, dst_type].unsqueeze(2)
                k_j = self.gather_neighbors(k_all[:, src_type], neighbor_index)
                v_j = self.gather_neighbors(v_all[:, src_type], neighbor_index)
                score = (q_i * k_j).sum(dim=-1) * self.scale
                score = score + self.relation_bias[group_idx].view(1, 1, 1, self.num_heads)
                alpha = score.softmax(dim=2).unsqueeze(-1)
                message = (alpha * v_j).sum(dim=2).reshape(b, n, c)
                out[:, dst_type] = out[:, dst_type] + group_weights[group_idx] * self.out_proj[group_idx](message)
                counts[dst_type] += 1

        out = out / counts.view(1, num_modalities, 1, 1).clamp_min(1.0)
        return self.norm(tokens + self.dropout(out))

    def build_knn_index(self, dst_tokens, src_tokens):
        with torch.no_grad():
            dst_tokens = F.normalize(dst_tokens.detach(), dim=-1)
            src_tokens = F.normalize(src_tokens.detach(), dim=-1)
            b, n, _ = dst_tokens.shape
            k = min(self.k, n)
            affinity = dst_tokens.matmul(src_tokens.transpose(1, 2))
            knn_index = affinity.topk(k=k, dim=-1, largest=True).indices
            diagonal = torch.arange(n, device=dst_tokens.device).view(1, n, 1).expand(b, -1, -1)
            return torch.cat([diagonal, knn_index], dim=-1)

    @staticmethod
    def gather_neighbors(x, neighbor_index):
        b = x.shape[0]
        batch_index = torch.arange(b, device=x.device).view(b, 1, 1)
        return x[batch_index, neighbor_index]


class GraphTransformerMixer(nn.Module):
    """
    Homogeneous graph-transformer mixer after grouped RGAT. It mirrors ConxGNN's
    idea of converting hetero nodes to one homogeneous graph before TransformerConv,
    but keeps the implementation dependency-free and batched.
    """
    def __init__(self, dim, num_heads=4, k=12, dropout=0.0, bias=False):
        super(GraphTransformerMixer, self).__init__()
        assert dim % num_heads == 0, 'dim must be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.k = k
        self.q = nn.Linear(dim, dim, bias=bias)
        self.k_proj = nn.Linear(dim, dim, bias=bias)
        self.v = nn.Linear(dim, dim, bias=bias)
        self.out_proj = nn.Linear(dim, dim, bias=bias)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2, bias=bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim, bias=bias),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, knn_tokens):
        b, m, n, c = tokens.shape
        x = tokens.reshape(b, m * n, c)
        knn_x = knn_tokens.reshape(b, m * n, c)
        neighbor_index = self.build_knn_index(knn_x)

        x_norm = self.norm1(x)
        q = self.q(x_norm).view(b, m * n, self.num_heads, self.head_dim).unsqueeze(2)
        k = self.k_proj(x_norm).view(b, m * n, self.num_heads, self.head_dim)
        v = self.v(x_norm).view(b, m * n, self.num_heads, self.head_dim)
        k_j = GroupedRGATLayer.gather_neighbors(k, neighbor_index)
        v_j = GroupedRGATLayer.gather_neighbors(v, neighbor_index)

        score = (q * k_j).sum(dim=-1) * self.scale
        alpha = score.softmax(dim=2).unsqueeze(-1)
        message = (alpha * v_j).sum(dim=2).reshape(b, m * n, c)
        x = x + self.dropout(self.out_proj(message))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x.reshape(b, m, n, c)

    def build_knn_index(self, tokens):
        with torch.no_grad():
            tokens = F.normalize(tokens.detach(), dim=-1)
            b, num_nodes, _ = tokens.shape
            k = min(self.k, num_nodes)
            affinity = tokens.matmul(tokens.transpose(1, 2))
            knn_index = affinity.topk(k=k, dim=-1, largest=True).indices
            diagonal = torch.arange(num_nodes, device=tokens.device).view(1, num_nodes, 1).expand(b, -1, -1)
            return torch.cat([diagonal, knn_index], dim=-1)


class HeteroGraphFusion(nn.Module):
    """
    High-order semantic branch for AFEB. It pools four frequency/spatial modal
    maps into graph nodes, performs grouped RGAT and homogeneous graph-transformer
    mixing, then restores a residual feature map.
    """
    def __init__(self, dim, num_heads=4, pool_size=16, rgat_k=8, transformer_k=12,
                 dropout=0.0, bias=False):
        super(HeteroGraphFusion, self).__init__()
        self.dim = dim
        self.pool_size = pool_size
        self.input_proj = nn.Linear(dim, dim, bias=bias)
        self.type_embed = nn.Parameter(torch.zeros(4, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, pool_size * pool_size, dim))
        self.rgat = GroupedRGATLayer(dim, num_heads=num_heads, k=rgat_k, dropout=dropout, bias=bias)
        self.graph_transformer = GraphTransformerMixer(dim, num_heads=num_heads, k=transformer_k,
                                                       dropout=dropout, bias=bias)
        self.channel_high = CrossAttention(dim, num_head=num_heads, bias=bias)
        self.channel_low = CrossAttention(dim, num_head=num_heads, bias=bias)
        self.context_proj = Conv(dim * 4, dim * 2, kernel_size=1)
        self.sff = SFFModule(dim * 2)
        self.out_proj = nn.Sequential(
            ConvBNReLU(dim * 2, dim * 2, kernel_size=3, stride=1),
            Conv(dim * 2, dim * 2, kernel_size=1)
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.trunc_normal_(self.type_embed, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, f_high, f_low, s_high, s_low):
        b, c, h, w = f_high.shape
        graph_h = min(h, self.pool_size)
        graph_w = min(w, self.pool_size)
        features = [f_high, f_low, s_high, s_low]
        pooled = [
            F.adaptive_avg_pool2d(feat, output_size=(graph_h, graph_w))
            if graph_h != h or graph_w != w else feat
            for feat in features
        ]

        tokens = torch.stack(
            [feat.flatten(2).transpose(1, 2).contiguous() for feat in pooled],
            dim=1
        )
        knn_tokens = self.input_proj(tokens)
        tokens = knn_tokens + self.type_embed.unsqueeze(0) + self.get_pos_embed(graph_h, graph_w, tokens.device)

        tokens = self.rgat(tokens, knn_tokens)
        tokens = self.graph_transformer(tokens, knn_tokens)

        maps = tokens.transpose(2, 3).contiguous().view(b, 4, c, graph_h, graph_w)
        f_high_g, f_low_g, s_high_g, s_low_g = maps[:, 0], maps[:, 1], maps[:, 2], maps[:, 3]

        high_feature = self.channel_high(f_high_g, s_high_g)
        low_feature = self.channel_low(f_low_g, s_low_g)
        graph_context = self.context_proj(torch.cat([f_high_g, f_low_g, s_high_g, s_low_g], dim=1))
        out = self.sff(high_feature, low_feature, graph_context)
        out = self.out_proj(out)

        if graph_h != h or graph_w != w:
            out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)
        return out

    def get_pos_embed(self, graph_h, graph_w, device):
        if graph_h == self.pool_size and graph_w == self.pool_size:
            return self.pos_embed.to(device)
        pos = self.pos_embed.transpose(2, 3).contiguous().view(1, 1, self.dim, self.pool_size, self.pool_size)
        pos = pos.view(1, self.dim, self.pool_size, self.pool_size)
        pos = F.interpolate(pos, size=(graph_h, graph_w), mode='bilinear', align_corners=False)
        pos = pos.flatten(2).transpose(1, 2).contiguous().unsqueeze(1)
        return pos.to(device)


## Adaptive Frequency Enhancement Block (AFEB)
class AFEBlock(nn.Module):
    """
    AFEBlock integrates Adaptive Frequency and Spatial feature Interaction Module (AFSIM)
    with Spatial Conv Module (SCM) and Selective Feature Fusion Module (SFFModule) to enhance
    feature representation by combining high and low frequency features.
    """
    def __init__(self, dim, num_heads, bias, in_dim=3, use_hgb=False, hgb_k=30, hgb_pool_size=32,
                 use_hgf=True, graph_pool_size=16, graph_rgat_k=8, graph_transformer_k=12):
        super(AFEBlock, self).__init__()
        self.AFSIM = AFSIModule(dim, num_heads, bias, in_dim)
        self.SCM = SCModule(dim)
        self.fusion = SFFModule(dim)
        self.use_hgb = use_hgb
        if self.use_hgb:
            self.hgb = HyperGraphConvBranch(dim, k=hgb_k, pool_size=hgb_pool_size, bias=bias)
            self.hgb_proj = nn.Conv2d(dim, dim, 1, bias=bias)
            self.hgb_scale = nn.Parameter(torch.tensor(0.1))
        self.use_hgf = use_hgf
        if self.use_hgf:
            self.graph_fusion = HeteroGraphFusion(dim // 2, num_heads=num_heads, pool_size=graph_pool_size,
                                                  rgat_k=graph_rgat_k,
                                                  transformer_k=graph_transformer_k, bias=bias)
            self.graph_scale = nn.Parameter(torch.tensor(0.1))
            self.graph_gate = nn.Sequential(
                nn.Conv2d(dim * 2, dim, 1, bias=True),
                nn.Sigmoid()
            )
            nn.init.constant_(self.graph_gate[0].bias, -2.0)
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
        graph_branch = self.graph_fusion(high_feature, low_feature, s_high, s_low) if self.use_hgf else None
        if self.use_hgb:
            hgb_branch = self.hgb_proj(self.hgb(x))
            result = shortcut + afe_branch + self.hgb_scale * hgb_branch
        else:
            result = shortcut + afe_branch
        if graph_branch is not None:
            graph_gate = self.graph_gate(torch.cat([shortcut, graph_branch], dim=1))
            result = result + self.graph_scale * graph_gate * graph_branch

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


class GATv2Conv(nn.Module):
    """
    Local batched GATv2 layer following the original GATv2 attention form:
    a^T LeakyReLU(Theta_l x_i + Theta_r x_j), then softmax over each node's neighbors.
    """
    def __init__(self, dim, num_heads=4, bias=False, negative_slope=0.2):
        super(GATv2Conv, self).__init__()
        assert dim % num_heads == 0, 'dim must be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.lin_l = nn.Linear(dim, dim, bias=bias)
        self.lin_r = nn.Linear(dim, dim, bias=bias)
        self.att = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        self.out_proj = nn.Linear(dim, dim, bias=bias)
        self.negative_slope = negative_slope
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_l.weight)
        nn.init.xavier_uniform_(self.lin_r.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.xavier_uniform_(self.att)
        if self.lin_l.bias is not None:
            nn.init.constant_(self.lin_l.bias, 0)
            nn.init.constant_(self.lin_r.bias, 0)
            nn.init.constant_(self.out_proj.bias, 0)

    def forward(self, x, neighbor_index):
        b, n, _ = x.shape
        x_l = self.lin_l(x).view(b, n, self.num_heads, self.head_dim)
        x_r = self.lin_r(x).view(b, n, self.num_heads, self.head_dim)

        batch_index = torch.arange(b, device=x.device).view(b, 1, 1)
        x_j = x_r[batch_index, neighbor_index]
        x_i = x_l.unsqueeze(2)
        score_feature = F.leaky_relu(x_i + x_j, negative_slope=self.negative_slope)
        score = (score_feature * self.att).sum(dim=-1)
        alpha = score.softmax(dim=2).unsqueeze(-1)
        out = (alpha * x_j).sum(dim=2)
        out = out.reshape(b, n, self.num_heads * self.head_dim)
        return self.out_proj(out)


class HomogeneousGATv2SkipFusion(nn.Module):
    """
    Fuse encoder and decoder skip features by building one homogeneous kNN graph
    over concatenated decoder and encoder spatial tokens.
    """
    def __init__(self, dim, num_heads=4, k=12, pool_size=64, knn_chunk_size=256, bias=False):
        super(HomogeneousGATv2SkipFusion, self).__init__()
        self.k = k
        self.pool_size = pool_size
        self.knn_chunk_size = knn_chunk_size
        self.source_embedding = nn.Parameter(torch.zeros(2, 1, dim))
        self.node_norm = nn.LayerNorm(dim)
        self.gat = GATv2Conv(dim, num_heads=num_heads, bias=bias)
        self.merge_norm = nn.LayerNorm(dim)
        self.merge_proj = nn.Linear(dim, dim, bias=bias)
        self.shortcut_proj = nn.Conv2d(dim, dim, 1, bias=bias)
        self.branch_proj = nn.Conv2d(dim, dim, 1, bias=bias)
        self.gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=True),
            nn.Sigmoid()
        )
        nn.init.constant_(self.gate[0].bias, -2.0)

    def forward(self, x, y):
        assert x.shape == y.shape, 'Skip fusion expects encoder and decoder features with the same shape'
        b, c, h, w = x.shape
        graph_h = min(h, self.pool_size)
        graph_w = min(w, self.pool_size)

        graph_x = x
        graph_y = y
        if graph_h != h or graph_w != w:
            graph_x = F.adaptive_avg_pool2d(x, output_size=(graph_h, graph_w))
            graph_y = F.adaptive_avg_pool2d(y, output_size=(graph_h, graph_w))

        x_tokens = graph_x.flatten(2).transpose(1, 2).contiguous()
        y_tokens = graph_y.flatten(2).transpose(1, 2).contiguous()
        num_spatial_nodes = x_tokens.shape[1]
        x_tokens = x_tokens + self.source_embedding[0].unsqueeze(0)
        y_tokens = y_tokens + self.source_embedding[1].unsqueeze(0)
        tokens = torch.cat([x_tokens, y_tokens], dim=1)
        tokens = self.node_norm(tokens)

        neighbor_index = self.build_knn_index(tokens)
        tokens = self.gat(tokens, neighbor_index)
        tokens = self.merge_proj(self.merge_norm(tokens))

        x_out, y_out = tokens.split(num_spatial_nodes, dim=1)
        graph_out = x_out + y_out
        graph_out = graph_out.transpose(1, 2).contiguous().view(b, c, graph_h, graph_w)

        if graph_h != h or graph_w != w:
            graph_out = F.interpolate(graph_out, size=(h, w), mode='bilinear', align_corners=False)

        shortcut = self.shortcut_proj((x + y) * 0.5)
        graph_out = self.branch_proj(graph_out)
        gate = self.gate(torch.cat([shortcut, graph_out], dim=1))
        return shortcut + gate * graph_out

    def build_knn_index(self, tokens):
        with torch.no_grad():
            tokens = F.normalize(tokens.detach(), dim=-1)
            b, num_nodes, _ = tokens.shape
            k = min(self.k, num_nodes)
            knn_chunks = []
            for start in range(0, num_nodes, self.knn_chunk_size):
                end = min(start + self.knn_chunk_size, num_nodes)
                affinity = tokens[:, start:end, :].matmul(tokens.transpose(1, 2))
                knn_chunks.append(affinity.topk(k=k, dim=-1, largest=True).indices)
            return torch.cat(knn_chunks, dim=1)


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
                 use_skip_gat=True,
                 skip_gat_k=12,
                 skip_gat_pool_size=64,
                 use_hgf=True,
                 graph_pool_size=16,
                 graph_rgat_k=8,
                 graph_transformer_k=12,
                 ):
        super(Decoder, self).__init__()
        self.decoder = decoder
        self.use_skip_gat = use_skip_gat
        if self.decoder:
            self.AFEB1 = AFEBlock(decode_channels * 2 ** 3, num_heads=heads[2], bias=bias,
                                  use_hgb=use_hgb, hgb_k=hgb_k, hgb_pool_size=hgb_pool_size,
                                  use_hgf=use_hgf, graph_pool_size=graph_pool_size,
                                  graph_rgat_k=graph_rgat_k, graph_transformer_k=graph_transformer_k)
            self.AFEB2 = AFEBlock(decode_channels * 2 ** 2, num_heads=heads[2], bias=bias,
                                  use_hgb=use_hgb, hgb_k=hgb_k, hgb_pool_size=hgb_pool_size,
                                  use_hgf=use_hgf, graph_pool_size=graph_pool_size,
                                  graph_rgat_k=graph_rgat_k, graph_transformer_k=graph_transformer_k)
            self.AFEB3 = AFEBlock(decode_channels * 2 ** 1, num_heads=heads[2], bias=bias,
                                  use_hgb=use_hgb, hgb_k=hgb_k, hgb_pool_size=hgb_pool_size,
                                  use_hgf=use_hgf, graph_pool_size=graph_pool_size,
                                  graph_rgat_k=graph_rgat_k, graph_transformer_k=graph_transformer_k)

        self.up4 = nn.Conv2d(decode_channels * 2 ** 3, decode_channels * 2 ** 2, 1)
        self.up3 = nn.Conv2d(decode_channels * 2 ** 2, decode_channels * 2 ** 1, 1)
        self.up2 = nn.Conv2d(decode_channels * 2 ** 1, decode_channels * 2 ** 0, 1)

        if self.use_skip_gat:
            self.skip_fusion3 = HomogeneousGATv2SkipFusion(int(decode_channels * 2 ** 2), num_heads=heads[2],
                                                           k=skip_gat_k, pool_size=skip_gat_pool_size, bias=bias)
            self.skip_fusion2 = HomogeneousGATv2SkipFusion(int(decode_channels * 2 ** 1), num_heads=heads[1],
                                                           k=skip_gat_k, pool_size=skip_gat_pool_size, bias=bias)
            self.skip_fusion1 = HomogeneousGATv2SkipFusion(int(decode_channels * 2 ** 0), num_heads=heads[0],
                                                           k=skip_gat_k, pool_size=skip_gat_pool_size, bias=bias)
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
        self.init_weight()

    def forward(self, x, res1, res2, res3, res4, h, w):

        # AFEB1
        inp_dec_level4 = self.AFEB1(x, res4)
        inp_dec_level4 = self.up4(inp_dec_level4)
        inp_dec_level3 = F.interpolate(inp_dec_level4, scale_factor=2, mode='bilinear', align_corners=False)
        if self.use_skip_gat:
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
        if self.use_skip_gat:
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
        if self.use_skip_gat:
            inp_dec_level1 = self.skip_fusion1(inp_dec_level1, res1)
        else:
            inp_dec_level1 = torch.cat([inp_dec_level1, res1], 1)
            inp_dec_level1 = self.reduce_level1(inp_dec_level1)
        # TB3
        out = self.TB3(inp_dec_level1)
        # out = self.fre4(x, inp_dec_level1)

        # out = self.decoder_level1(out)
        out = self.segmentation_head(out)
        out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)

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
                 use_skip_gat=True,
                 skip_gat_k=12,
                 skip_gat_pool_size=64,
                 use_hgf=True,
                 graph_pool_size=16,
                 graph_rgat_k=8,
                 graph_transformer_k=12,
                 ):
        super().__init__()

        self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32,
                                          out_indices=(1, 2, 3, 4), pretrained=False)
        

        state_dict = load_file('/root/autodl-tmp/model.safetensors')
        self.backbone.load_state_dict(state_dict, strict=False)
        encoder_channels = self.backbone.feature_info.channels()

        self.decoder = Decoder(encoder_channels, decode_channels, dropout, num_classes=num_classes,
                               use_hgb=use_hgb, hgb_k=hgb_k, hgb_pool_size=hgb_pool_size,
                               use_skip_gat=use_skip_gat, skip_gat_k=skip_gat_k,
                               skip_gat_pool_size=skip_gat_pool_size,
                               use_hgf=use_hgf, graph_pool_size=graph_pool_size,
                               graph_rgat_k=graph_rgat_k, graph_transformer_k=graph_transformer_k)

    def forward(self, x):
        h, w = x.size()[-2:]
        res1, res2, res3, res4 = self.backbone(x)
        if self.training:
            x = self.decoder(x, res1, res2, res3, res4, h, w)
            return x
        else:
            x = self.decoder(x, res1, res2, res3, res4, h, w)
            return x
