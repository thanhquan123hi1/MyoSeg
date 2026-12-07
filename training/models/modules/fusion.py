"""Anatomy-guided multi-modal skip fusion and decoder attention gates."""
from __future__ import annotations
import torch
from torch import nn

from training.models.backbones.resnet_v2 import CANONICAL_MODALITIES, CONTRAST_PAIRS, normalize_modalities


class SSPA_AttentionGate(nn.Module):
    """Multi-Level Skip Attention Gate incorporating directional strip pooling and spatial-channel filtering.

    Placed at high-resolution skip connections (e.g. 64x64, C=64; 32x32, C=256)
    to suppress extracardiac thoracic background noise (chest wall, lungs, ribs)
    prior to concatenation with decoder features.

    Architecture:
    1. Bilinear upsampling of coarser gating signal g (if g is provided and has different resolution).
    2. Projections via 1x1 convolutions: conv_x(x) and conv_g(g).
    3. GroupNorm + ReLU feature fusion.
    4. Directional Strip Refinement via 1x3 and 3x1 depthwise convolutions.
    5. 1x1 Conv + Sigmoid producing attention mask alpha in [0.0, 1.0].
    6. Output: gated features x * alpha.

    Supports standalone gating (when g is None) via direct strip gating or OptimizedSSPANet(mode='attention_gate').
    Total parameter overhead: < 0.02M params across both skip gates combined (19,890 parameters).
    """

    def __init__(
        self,
        in_channels: int,
        gate_channels: int | None = None,
        inter_channels: int | None = None,
        mode: str = "strip_gate",
        reduction_ratio: int = 16,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.gate_channels = in_channels if gate_channels is None else gate_channels
        self.mode = mode
        self.reduction_ratio = reduction_ratio

        if inter_channels is None:
            inter_channels = max(min(in_channels, self.gate_channels) // 2, 16)
        self.inter_channels = inter_channels

        # Skip feature projection
        self.conv_x = nn.Conv2d(in_channels, inter_channels, 1, bias=False)
        # Gating signal projection
        self.conv_g = nn.Conv2d(self.gate_channels, inter_channels, 1, bias=False)

        # Normalization
        num_groups = min(8, inter_channels)
        while inter_channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=inter_channels)
        self.relu = nn.ReLU(inplace=True)

        # Directional Strip Refinement (1x3 and 3x1 depthwise separable)
        self.strip_h = nn.Conv2d(
            inter_channels,
            inter_channels,
            (3, 1),
            padding=(1, 0),
            groups=inter_channels,
            bias=False,
        )
        self.strip_w = nn.Conv2d(
            inter_channels,
            inter_channels,
            (1, 3),
            padding=(0, 1),
            groups=inter_channels,
            bias=False,
        )

        # 1x1 Conv + Sigmoid producing attention coefficient alpha in [0.0, 1.0]
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, 1, bias=True),
            nn.Sigmoid(),
        )

        # Optional full OptimizedSSPANet block for mode='sspanet'
        if mode in ("sspanet", "optimized_sspanet"):
            from training.models.modules.sspanet import OptimizedSSPANet
            self.sspanet_block = OptimizedSSPANet(
                in_channels=in_channels,
                reduction_ratio=reduction_ratio,
                mode="attention_gate",
            )

    @property
    def sspa_net(self):
        """Lazy accessor for OptimizedSSPANet module if needed."""
        if hasattr(self, "sspanet_block"):
            return self.sspanet_block
        from training.models.modules.sspanet import OptimizedSSPANet
        return OptimizedSSPANet(
            in_channels=self.in_channels,
            reduction_ratio=self.reduction_ratio,
            mode="attention_gate",
        )

    def forward(
        self,
        x: torch.Tensor,
        g: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.mode in ("sspanet", "optimized_sspanet") and hasattr(self, "sspanet_block"):
            if g is None:
                return self.sspanet_block(x, return_gate=return_attention) if return_attention else self.sspanet_block(x)

        if g is not None:
            if g.shape[2:] != x.shape[2:]:
                import torch.nn.functional as F
                g = F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=False)
            proj = self.conv_x(x) + self.conv_g(g)
        else:
            proj = self.conv_x(x)

        act = self.relu(self.gn(proj))
        strip = self.strip_h(act) + self.strip_w(act)
        alpha = self.psi(act + strip)

        out = x * alpha
        if return_attention:
            return out, alpha
        return out


def _gn_groups(channels: int, max_groups: int = 16) -> int:
    for g in (max_groups, 8, 4, 2, 1):
        if channels >= g and channels % g == 0:
            return g
    return 1


def _build_align_proj(channels: int, mid: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels, mid, kernel_size=1, bias=False),
        nn.GroupNorm(num_groups=_gn_groups(mid, 16), num_channels=mid),
        nn.ReLU(inplace=True),
    )


def _build_cine_wall_gate() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(4, 16, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(num_groups=4, num_channels=16),
        nn.ReLU(inplace=True),
        nn.Conv2d(16, 1, kernel_size=1, bias=True),
        nn.Sigmoid(),
    )


def _compute_4way_contrasts(
    q_cine: torch.Tensor, k_psir: torch.Tensor, k_t2w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.relu(k_psir - q_cine),
        torch.relu(k_psir - k_t2w),
        torch.relu(k_t2w - k_psir),
        torch.relu(k_t2w - q_cine),
    )


def _spatial_desc(x):
    return torch.cat((x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)), dim=1)


class _BaseAnatMeanContrastSkipFusion(nn.Module):
    """Shared wall-gated myocardial-mean contrast extraction for S3AnatMean skip variants."""

    def _init_anat_mean_dims(
        self, channels: int, modalities: tuple[str, ...] = CANONICAL_MODALITIES
    ) -> tuple[int, int, int, int]:
        if channels < 1:
            raise ValueError("channels must be positive")
        self.channels = channels
        self.modalities = normalize_modalities(modalities)
        self.contrast_pairs = tuple(
            (a, b) for a, b in CONTRAST_PAIRS if a in self.modalities and b in self.modalities
        )
        self.wall_dev_modalities = (
            self.modalities
            if len(self.modalities) == 1
            else tuple(m for m in ("psir", "t2w") if m in self.modalities)
        )
        mid = max(channels // 2, 32)
        in_terms = len(self.contrast_pairs) + len(self.wall_dev_modalities)
        return mid, _gn_groups(mid, 16), _gn_groups(channels, 16), mid * in_terms + 1

    def _init_anat_mean_projections(self, channels: int, mid: int) -> None:
        self.align_proj = _build_align_proj(channels, mid)
        self.wall_gate = _build_cine_wall_gate()

    @staticmethod
    def _wall_mean(feat: torch.Tensor, weight_fp32: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
        return ((feat.float() * weight_fp32).sum(dim=(2, 3), keepdim=True) / denom).to(feat.dtype)

    def _anat_mean_features(
        self, *feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(feats) != len(self.modalities):
            raise ValueError(f"Expected {len(self.modalities)} modality skips {self.modalities}, got {len(feats)}")
        base = sum(feats) / len(feats)
        aligned = {m: self.align_proj(x) for m, x in zip(self.modalities, feats)}
        anchor = aligned["cine"] if "cine" in aligned else aligned[self.modalities[0]]

        sp = torch.cat(
            (_spatial_desc(anchor), _spatial_desc(base)),
            dim=1,
        )
        g_wall = self.wall_gate(sp)
        w_fp32 = g_wall.float()
        denom = w_fp32.sum(dim=(2, 3), keepdim=True).clamp_min(1e-4)

        parts = [torch.relu(aligned[a] - aligned[b]) for a, b in self.contrast_pairs]
        for m in self.wall_dev_modalities:
            mu_m = self._wall_mean(aligned[m], w_fp32, denom)
            parts.append(torch.relu(aligned[m] - mu_m) * g_wall)
        parts.append(g_wall)
        feat = torch.cat(parts, dim=1)
        return base, feat


class AnatMeanNormalizedContrastSkipFusion(_BaseAnatMeanContrastSkipFusion):
    """Shared-basis S3 skip fusion enriched with wall-gated myocardial-mean deviation.

    Preserves NormalizedContrastSkipFusion (S3)'s shared align_proj and unified
    1x1 -> full 3x3 -> 1x1 contrast block so CINE/PSIR/T2w keep matched channel
    semantics and Scar/Edema/NormalMyo interact jointly, while adding:
      - CINE-anchored soft myocardial wall gate g_wall (suppresses bright outer blood pool)
      - Wall-mean-centered PSIR & T2w hyper-intensity (no /std noise amplification,
        and stays positive inside Scar even when raw PSIR < CINE as in dark-core cases).
    """

    def __init__(self, channels: int, modalities: tuple[str, ...] = CANONICAL_MODALITIES):
        super().__init__()
        mid, gn_mid, gn_out, in_ch = self._init_anat_mean_dims(channels, modalities)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(202672 + channels)
            self._init_anat_mean_projections(channels, mid)
            self.contrast_fuse = nn.Sequential(
                nn.Conv2d(in_ch, mid, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups=gn_mid, num_channels=mid),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, mid, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=gn_mid, num_channels=mid),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, channels, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups=gn_out, num_channels=channels),
            )
            self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, *feats: torch.Tensor) -> torch.Tensor:
        base, feat = self._anat_mean_features(*feats)
        return base + self.gamma * self.contrast_fuse(feat)
