"""Strip and style pooling for single-modality bottleneck features."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sspa_gn_groups(channels: int, max_groups: int = 8) -> int:
    groups = min(max_groups, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return groups


def _statistics_input(x: torch.Tensor) -> torch.Tensor:
    """Accumulate squares and variance in FP32 when using AMP."""
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def strip_rms(x: torch.Tensor, dim: int, epsilon: float = 1e-6) -> torch.Tensor:
    """Author's uncentered RMS statistic, retaining the pooled dimension."""
    return (_statistics_input(x).square().mean(dim=dim, keepdim=True) + epsilon).sqrt()


class _SafeBatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d that safely handles single-instance (1x1) spatial boundary conditions during training."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training and (input.numel() // input.size(1) <= 1):
            return F.batch_norm(
                input,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                False,
                self.momentum,
                self.eps,
            )
        return super().forward(input)


class SSPA_ZPoolChannelAttention(nn.Module):
    """Component A: Channel attention via multi-pooling (Z-Pool) and shared bottleneck MLP.

    Computes channel-wise attention logits M_c in R^(B x C x 1 x 1) using both
    average pooling and max pooling compressed via a shared MLP with reduction ratio r.
    """

    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        mid_channels = max(in_channels // reduction, 16)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes raw channel attention logits M_c in R^(B x C x 1 x 1)."""
        avg_pool = F.adaptive_avg_pool2d(x, 1)
        max_pool = F.adaptive_max_pool2d(x, 1)
        return self.mlp(avg_pool) + self.mlp(max_pool)


class SSPA_DirectionalStripPooling(nn.Module):
    """Component B: Directional strip pooling via depthwise separable convolutions and 1D projections.

    Captures long-range horizontal and vertical anatomical context using:
    - Strip pooling: (B, C, H, 1) and (B, C, 1, W)
    - 1D Bottleneck channel reduction (C -> C/r)
    - Depthwise convolutions (3x1 and 1x3)
    - 1D linear projection (C/r -> C) before 2D broadcast addition
    """

    def __init__(self, in_channels: int, reduction: int = 16, use_group_norm: bool = False):
        super().__init__()
        mid_channels = max(in_channels // reduction, 16)
        self.use_group_norm = bool(use_group_norm)

        def _norm(c: int) -> nn.Module:
            if self.use_group_norm:
                return nn.GroupNorm(_sspa_gn_groups(c, 8), c)
            return _SafeBatchNorm2d(c)

        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            _norm(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.conv_h = nn.Sequential(
            nn.Conv2d(
                mid_channels,
                mid_channels,
                (3, 1),
                padding=(1, 0),
                groups=mid_channels,
                bias=False,
            ),
            _norm(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.conv_w = nn.Sequential(
            nn.Conv2d(
                mid_channels,
                mid_channels,
                (1, 3),
                padding=(0, 1),
                groups=mid_channels,
                bias=False,
            ),
            _norm(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.expand = nn.Conv2d(mid_channels, in_channels, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes raw directional strip attention logits M_strip in R^(B x C x H x W)."""
        b, c, h, w = x.shape
        strip_h = F.adaptive_avg_pool2d(x, (h, 1))
        strip_w = F.adaptive_avg_pool2d(x, (1, w))

        red_h = self.reduce(strip_h)
        red_w = self.reduce(strip_w)

        feat_h = self.conv_h(red_h)
        feat_w = self.conv_w(red_w)

        # 1D linear projection before broadcast: mathematically identical to expanding after broadcast,
        # The expand projection uses H+W positions instead of H*W (8x at 16x16).
        exp_h = F.conv2d(feat_h, self.expand.weight, self.expand.bias)
        exp_w = F.conv2d(feat_w, self.expand.weight)
        return exp_h + exp_w


class SSPA_StylePooling(nn.Module):
    """Component C: Style pooling capturing 1st-order (mean) and 2nd-order (std dev) microtexture statistics.

    Clinical and Biophysical Relevance:
    - Normal myocardium exhibits uniform cellular structure (low spatial variance sigma).
    - Myocardial edema presents capillary leakage and diffuse hyperintensity (high mean mu, moderate sigma).
    - Myocardial scar exhibits patchy replacement fibrosis and contrast rim boundaries (high mu, high sigma).
    """

    def __init__(self, in_channels: int, reduction: int = 16, eps: float = 1e-6):
        super().__init__()
        mid_channels = max(in_channels // reduction, 16)
        self.eps = eps
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels * 2, mid_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes raw style recalibration logits M_style in R^(B x C x 1 x 1)."""
        x_fp = _statistics_input(x)
        mean = x_fp.mean(dim=(2, 3), keepdim=True)
        var = ((x_fp - mean) ** 2).mean(dim=(2, 3), keepdim=True)
        var = torch.clamp(var, min=0.0)
        std = torch.sqrt(var + self.eps)
        style_stats = torch.cat([mean, std], dim=1).to(x.dtype)
        return self.mlp(style_stats)


class OptimizedSSPANet(nn.Module):
    """Standardized, unified Strip-Style Pooling Attention Network.

    Combines Z-Pool Channel Attention, Depthwise Directional Strip Pooling,
    and Restored Style Pooling before a single sigmoid activation:
        gate = sigmoid(M_c + M_strip + M_style) in [0.0, 1.0]

    Modes:
    - 'residual': output = x + x * gate (for bottleneck feature refinement, [1.0x, 2.0x])
    - 'attention_gate': output = x * gate (for skip-connection noise suppression, [0.0x, 1.0x])
    """

    def __init__(
        self,
        in_channels: int = 1024,
        reduction_ratio: int = 16,
        reduction: int | None = None,
        mode: str = "residual",
        is_skip_gate: bool = False,
        eps: float = 1e-6,
        use_group_norm: bool = False,
    ):
        super().__init__()
        r = reduction if reduction is not None else reduction_ratio
        if is_skip_gate:
            mode = "attention_gate"
        if mode not in ("residual", "attention_gate"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'residual' or 'attention_gate'")
        self.in_channels = in_channels
        self.reduction_ratio = r
        self.mode = mode
        self.is_skip_gate = is_skip_gate
        self.use_group_norm = bool(use_group_norm)

        self.channel_attn = SSPA_ZPoolChannelAttention(in_channels, reduction=r)
        self.strip_pooling = SSPA_DirectionalStripPooling(in_channels, reduction=r, use_group_norm=self.use_group_norm)
        self.style_pooling = SSPA_StylePooling(in_channels, reduction=r, eps=eps)

    def compute_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute unified additive projection logits before activation."""
        m_c = self.channel_attn(x)
        m_strip = self.strip_pooling(x)
        m_style = self.style_pooling(x)
        return m_c + m_strip + m_style

    def forward(
        self,
        x: torch.Tensor,
        return_gate: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        logits = self.compute_logits(x)
        gate = torch.sigmoid(logits)
        if self.mode == "attention_gate":
            out = x * gate
        else:
            out = x + x * gate
        if return_gate:
            return out, gate
        return out
