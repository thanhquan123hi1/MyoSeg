"""Multiscale contrast fusion at the encoder bottleneck."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

from training.models.backbones.resnet_v2 import CANONICAL_MODALITIES, CONTRAST_PAIRS, normalize_modalities


def _get_group_norm_groups(channels: int, max_groups: int = 32) -> int:
    """Find the largest divisor of channels up to max_groups for GroupNorm."""
    for g in (max_groups, 16, 8, 4, 2, 1):
        if channels >= g and channels % g == 0:
            return g
    return 1


class MultiScaleSymmetricContrastBottleneck(nn.Module):
    """E5-anchored bottleneck with 4-way symmetric contrast, multi-scale 3x3 pyramid, and global slice gate.

    Upgrades ResidualContrastBottleneck (B1R) with:
      1. 4-way symmetric rectified differences in shared GroupNorm-aligned space:
         - d_scar_cine  = ReLU(f_psir - f_cine): LGE/PSIR hyper-enhancement over CINE
         - d_scar_t2    = ReLU(f_psir - f_t2w):  Pure Scar excess over T2w (suppresses Edema-as-Scar FP)
         - d_edema_pure = ReLU(f_t2w  - f_psir): Pure Edema excess over PSIR (suppresses Scar-as-Edema FP)
         - d_aar        = ReLU(f_t2w  - f_cine): Total Area-at-Risk excess over CINE
      2. Wide 256-ch multi-scale spatial pyramid (Full 3x3 Conv + Dilated 3x3 Conv + residual shortcut).
      3. Global Peak-to-Mean Slice Gate (compares slice peak against slice mean to suppress negative-slice FP).
    """

    def __init__(
        self,
        in_channels: int = 1024,
        latent_dim: int = 256,
        out_channels: int = 512,
        modalities: tuple[str, ...] = CANONICAL_MODALITIES,
        use_contrast: bool = True,
    ):
        super().__init__()
        if in_channels < 1 or latent_dim < 1 or out_channels < 1:
            raise ValueError("Bottleneck fusion channel dimensions must be positive")
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.out_channels = out_channels
        self.modalities = normalize_modalities(modalities)
        self.use_contrast = bool(use_contrast)
        self.contrast_pairs = (
            tuple((a, b) for a, b in CONTRAST_PAIRS if a in self.modalities and b in self.modalities)
            if self.use_contrast
            else ()
        )

        self.proj_in = nn.Sequential(
            nn.Conv2d(in_channels, latent_dim, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=_get_group_norm_groups(latent_dim, 32), num_channels=latent_dim),
            nn.ReLU(inplace=True),
        )
        self.proj_out = nn.Sequential(
            nn.Conv2d(latent_dim * len(self.modalities), out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=_get_group_norm_groups(out_channels, 32), num_channels=out_channels),
            nn.ReLU(inplace=False),
        )

        if self.contrast_pairs:
            mid = max(latent_dim, 64)
            g_mid = _get_group_norm_groups(mid, 32)
            g_out = _get_group_norm_groups(out_channels, 32)
            gate_hidden = max(mid // 4, 16)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(202611 + in_channels + latent_dim + out_channels)
                self.compress = nn.Sequential(
                    nn.Conv2d(latent_dim * len(self.contrast_pairs), mid, kernel_size=1, bias=False),
                    nn.GroupNorm(num_groups=g_mid, num_channels=mid),
                    nn.ReLU(inplace=True),
                )
                self.ms_conv3x3 = nn.Conv2d(mid, mid, kernel_size=3, padding=1, bias=False)
                self.ms_dilated = nn.Conv2d(mid, mid, kernel_size=3, padding=2, dilation=2, groups=mid, bias=False)
                self.ms_norm = nn.GroupNorm(num_groups=g_mid, num_channels=mid)
                self.slice_gate = nn.Sequential(
                    nn.Conv2d(mid * 2, gate_hidden, kernel_size=1, bias=True),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(gate_hidden, mid, kernel_size=1, bias=True),
                    nn.Sigmoid(),
                )
                self.expand = nn.Sequential(
                    nn.Conv2d(mid, out_channels, kernel_size=1, bias=False),
                    nn.GroupNorm(num_groups=g_out, num_channels=out_channels),
                )
                self.contrast_gamma = nn.Parameter(torch.zeros(1, out_channels, 1, 1))
        else:
            self.compress = None
            self.ms_conv3x3 = None
            self.ms_dilated = None
            self.ms_norm = None
            self.slice_gate = None
            self.expand = None
            self.contrast_gamma = None

    def forward(self, *feats: torch.Tensor) -> torch.Tensor:
        if len(feats) != len(self.modalities):
            raise ValueError(f"Expected {len(self.modalities)} modality features {self.modalities}, got {len(feats)}")
        projected = {m: self.proj_in(f) for m, f in zip(self.modalities, feats)}
        base_out = self.proj_out(torch.cat([projected[m] for m in self.modalities], dim=1))
        if not self.contrast_pairs:
            return base_out

        diffs = [F.relu(projected[a] - projected[b]) for a, b in self.contrast_pairs]
        c = self.compress(torch.cat(diffs, dim=1))
        m = F.relu(self.ms_norm(self.ms_conv3x3(c) + self.ms_dilated(c) + c), inplace=True)
        m_avg = m.mean(dim=(2, 3), keepdim=True)
        m_max = m.amax(dim=(2, 3), keepdim=True)
        g = self.slice_gate(torch.cat((m_avg, m_max - m_avg), dim=1))
        delta = self.expand(m * g)
        return F.relu(base_out + self.contrast_gamma * delta, inplace=True)
