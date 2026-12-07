"""Full-resolution residual decoder and modality-conditioned segmentation head."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

from training.models.backbones.resnet_v2 import CANONICAL_MODALITIES, normalize_modalities


def _gn_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class ResidualFullConvDecoderBlock(nn.Module):
    """Full-width residual 3x3 convolutional decoder stage without skip-channel crushing.

    Replaces SlimDecoderBlock's 8x skip compression and depthwise-only convs with:
      1. 2x bilinear upsampling + 1x1 GroupNorm residual shortcut (x_up).
      2. Full-width 1x1 skip projection (skip_channels -> out_channels).
      3. Two dense 3x3 Conv + GroupNorm layers over concatenated [x_up, skip_proj],
         added back to x_up before final ReLU.
    """

    def __init__(self, in_channels: int, skip_channels: int = 0, out_channels: int = 64):
        super().__init__()
        self.in_channels = in_channels
        self.skip_channels = skip_channels
        self.out_channels = out_channels

        gn_out = _gn_groups(out_channels, 16)
        self.proj_in = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=gn_out, num_channels=out_channels),
            nn.ReLU(inplace=True),
        )
        if skip_channels > 0:
            self.proj_skip = nn.Sequential(
                nn.Conv2d(skip_channels, out_channels, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups=gn_out, num_channels=out_channels),
                nn.ReLU(inplace=True),
            )
            conv_in = 2 * out_channels
        else:
            self.proj_skip = None
            conv_in = out_channels

        self.conv_block = nn.Sequential(
            nn.Conv2d(conv_in, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=gn_out, num_channels=out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=gn_out, num_channels=out_channels),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        target_hw = skip.shape[2:] if (skip is not None and self.proj_skip is not None) else None
        if target_hw is not None:
            x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        else:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x_up = self.proj_in(x)
        if skip is not None and self.proj_skip is not None:
            s = self.proj_skip(skip)
            res = self.conv_block(torch.cat((x_up, s), dim=1))
        else:
            res = self.conv_block(x_up)
        return F.relu(x_up + res, inplace=True)


class ModalityPriorAuxHeads(nn.Module):
    """Inference-active biophysical modality-prior FPN heads + physics-consistent prototype heads.

    Upgrades ModalityAuxSupervisionHeads for SplitA-FullRes-M2Plus:
      1. Runs lightweight 4-scale FPN heads for CINE (bg vs ring), PSIR (bg vs non-scar myo vs scar),
         and T2w (bg vs normal myo vs AAR) at BOTH train and eval time, leveraging full-res 128x128 skip3.
      2. Injects a detached 8-channel biophysical probability prior (including union myocardial ring
         max(p_ring_cine, p_ring_psir, p_ring_t2w) so bright-LGE / dark-CINE scar tails never drop to
         background) into d4 via a zero-initialized 3x3 residual fusion block.
      3. During training, projects 2-scale (H/2, H/4) features and learnable prototypes strictly matching
         CMR physics for vectorized prototype contrastive supervision (proto_phys_v2).
    """

    def __init__(
        self,
        skip_channels: tuple[int, ...] = (512, 256, 64, 32),
        dec_channels: tuple[int, int, int, int] = (256, 128, 64, 64),
        fpn_dim: int = 32,
        embed_dim: int = 64,
        use_contrast: bool = True,
        modalities: tuple[str, ...] = CANONICAL_MODALITIES,
    ):
        super().__init__()
        self.skip_channels = tuple(skip_channels)
        self.dec_channels = tuple(dec_channels)
        self.fpn_dim = fpn_dim
        self.embed_dim = embed_dim
        self.use_contrast = bool(use_contrast)
        self.modalities = normalize_modalities(modalities)
        self.has_skip3 = len(self.skip_channels) >= 4 and self.skip_channels[3] > 0

        prior_channels = (
            len(self.modalities)
            + 2
            + int("psir" in self.modalities)
            + int("t2w" in self.modalities)
            + int("psir" in self.modalities and "t2w" in self.modalities)
        )

        s0, s1, s2 = self.skip_channels[:3]
        s3 = self.skip_channels[3] if self.has_skip3 else 0
        d1_ch, d2_ch, d3_ch, d4_ch = self.dec_channels
        gn_fpn = _gn_groups(fpn_dim, 8)
        gn_d4 = _gn_groups(d4_ch, 16)
        gn_emb = _gn_groups(embed_dim, 8)

        def _make_fpn_head(out_classes: int) -> nn.ModuleDict:
            layers: dict[str, nn.Module] = {
                "p0": nn.Conv2d(s0, fpn_dim, kernel_size=1, bias=False),
                "p1": nn.Conv2d(s1, fpn_dim, kernel_size=1, bias=False),
                "p2": nn.Conv2d(s2, fpn_dim, kernel_size=1, bias=False),
                "mid_refine": nn.Sequential(
                    nn.GroupNorm(num_groups=gn_fpn, num_channels=fpn_dim),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=gn_fpn, num_channels=fpn_dim),
                    nn.ReLU(inplace=True),
                ),
                "out_head": nn.Sequential(
                    nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=gn_fpn, num_channels=fpn_dim),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(fpn_dim, out_classes, kernel_size=1, bias=True),
                ),
            }
            if s3 > 0:
                layers["p3"] = nn.Conv2d(s3, fpn_dim, kernel_size=1, bias=False)
            return nn.ModuleDict(layers)

        def _make_embed_proj(in_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_ch, embed_dim, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups=gn_emb, num_channels=embed_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=True),
            )

        head_classes = {"cine": 2, "psir": 3, "t2w": 3}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(202771 + sum(self.skip_channels) + sum(self.dec_channels))
            for mod in CANONICAL_MODALITIES:
                setattr(
                    self,
                    f"head_{mod}",
                    _make_fpn_head(head_classes[mod]) if mod in self.modalities else None,
                )

            self.prior_fuse = nn.Sequential(
                nn.Conv2d(d4_ch + prior_channels, d4_ch, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups=gn_d4, num_channels=d4_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(d4_ch, d4_ch, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=gn_d4, num_channels=d4_ch),
            )
            self.prior_gamma = nn.Parameter(torch.zeros(1, d4_ch, 1, 1))

            if self.use_contrast:
                # 2 spatial scales ordered [H/2 (64x64), H/4 (32x32)]
                for mod in CANONICAL_MODALITIES:
                    if mod in self.modalities:
                        setattr(self, f"embed_{mod}", nn.ModuleList([_make_embed_proj(s2), _make_embed_proj(s1)]))
                    else:
                        setattr(self, f"embed_{mod}", None)
                self.embed_fused = nn.ModuleList([_make_embed_proj(d3_ch), _make_embed_proj(d2_ch)])

                for mod in CANONICAL_MODALITIES:
                    if mod in self.modalities:
                        setattr(self, f"protos_{mod}", nn.Parameter(torch.randn(2, 2, embed_dim) * 0.1))
                    else:
                        self.register_parameter(f"protos_{mod}", None)
                self.protos_fused = nn.Parameter(torch.randn(2, 3, embed_dim) * 0.1)
            else:
                self.embed_cine = None
                self.embed_psir = None
                self.embed_t2w = None
                self.embed_fused = None
                self.protos_cine = None
                self.protos_psir = None
                self.protos_t2w = None
                self.protos_fused = None

    @staticmethod
    def _run_fpn(head: nn.ModuleDict, skips: list[torch.Tensor], target_hw: tuple[int, int]) -> torch.Tensor:
        s0, s1, s2 = skips[0], skips[1], skips[2]
        hw_mid = s2.shape[2:]
        f_mid = head["mid_refine"](
            F.interpolate(head["p0"](s0), size=hw_mid, mode="bilinear", align_corners=False)
            + F.interpolate(head["p1"](s1), size=hw_mid, mode="bilinear", align_corners=False)
            + head["p2"](s2)
        )
        f_hr = F.interpolate(f_mid, size=target_hw, mode="bilinear", align_corners=False)
        if "p3" in head and len(skips) >= 4:
            s3 = skips[3]
            if s3.shape[2:] != target_hw:
                s3 = F.interpolate(s3, size=target_hw, mode="bilinear", align_corners=False)
            f_hr = f_hr + head["p3"](s3)
        return head["out_head"](f_hr)

    def forward_with_prior(
        self,
        d4: torch.Tensor,
        skips_by_mod: dict[str, list[torch.Tensor]],
        d2: torch.Tensor,
        d3: torch.Tensor,
        target_hw: tuple[int, int],
        use_prior_guidance: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, object]]:
        out: dict[str, object] = {}
        if use_prior_guidance:
            aux_logits = {
                mod: self._run_fpn(getattr(self, f"head_{mod}"), skips_by_mod[mod], target_hw)
                for mod in self.modalities
            }

            with torch.no_grad():
                probs = {mod: aux_logits[mod].float().softmax(1) for mod in self.modalities}
                ring_probs: dict[str, torch.Tensor] = {}
                if "cine" in probs:
                    ring_probs["cine"] = probs["cine"][:, 1:2]
                if "psir" in probs:
                    ring_probs["psir"] = probs["psir"][:, 1:2] + probs["psir"][:, 2:3]
                if "t2w" in probs:
                    ring_probs["t2w"] = probs["t2w"][:, 1:2] + probs["t2w"][:, 2:3]

                ring_list = [ring_probs[mod] for mod in self.modalities]
                p_union_ring = ring_list[0]
                for p_ring in ring_list[1:]:
                    p_union_ring = torch.maximum(p_union_ring, p_ring)
                p_mean_ring = sum(ring_list) / len(ring_list)

                prior_parts = list(ring_list) + [p_union_ring, p_mean_ring]
                if "psir" in probs:
                    p_scar_p = probs["psir"][:, 2:3]
                    prior_parts.append(p_scar_p)
                if "t2w" in probs:
                    p_aar_t = probs["t2w"][:, 2:3]
                    prior_parts.append(p_aar_t)
                if "psir" in probs and "t2w" in probs:
                    prior_parts.append(torch.relu(p_aar_t - p_scar_p))

                prior_map = torch.cat(prior_parts, dim=1)
                wall_mask: torch.Tensor | None = (0.85 * p_mean_ring + 0.15 * p_union_ring).clamp(0.0, 1.0)

            d4_refined = F.relu(
                d4 + self.prior_gamma * self.prior_fuse(torch.cat((d4, prior_map.to(d4.dtype)), dim=1)),
                inplace=True,
            )
            for mod in self.modalities:
                out[f"aux_{mod}"] = aux_logits[mod]
        else:
            d4_refined = d4
            wall_mask = None

        if self.training and self.use_contrast and self.embed_fused is not None:
            for mod in self.modalities:
                embeds = getattr(self, f"embed_{mod}")
                skips = skips_by_mod[mod]
                out[f"emb_{mod}"] = [proj(s) for proj, s in zip(embeds, (skips[2], skips[1]))]
                out[f"protos_{mod}"] = getattr(self, f"protos_{mod}")
            out["emb_fused"] = [proj(d) for proj, d in zip(self.embed_fused, (d3, d2))]
            out["protos_fused"] = self.protos_fused
        return d4_refined, wall_mask, out


class WallMaskedDynamicHead(nn.Module):
    """Myocardial-wall-masked Peak+Mean dynamic classification head + multi-scale 128x128 refinement.

    Fixes DynamicSliceConditionedHead's unmasked whole-image GAP (where 86.5% background
    blood-pool/chest pixels biased dynamic thresholds and hurt EdemaIncl):
      1. Multi-scale 128x128 residual edge refinement (full 3x3 + dilated 3x3).
      2. Pools multi-scale context features strictly within the myocardial wall mask (wall mean
         + wall peak-minus-mean excess), capturing both myocardial baseline intensity and focal
         lesion contrast while remaining 100% invariant to background brightness.
      3. Zero-initialized 2-layer dynamic 1x1 classifier conditioned on per-slice wall context
         and learnable class prototypes.
    """

    def __init__(
        self,
        in_channels: int = 64,
        num_classes: int = 4,
        context_channels: tuple[int, ...] = (512, 256, 128, 64),
        ctx_dim: int = 64,
        precls_dim: int = 12,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.ctx_dim = ctx_dim
        self.precls_dim = precls_dim

        gn_in = _gn_groups(in_channels, 16)
        gate_mid = max(in_channels // 4, 16)
        gn_gate = _gn_groups(gate_mid, 8)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(202781 + in_channels + num_classes + sum(context_channels))
            self.edge_local = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
            self.edge_dilated = nn.Conv2d(
                in_channels, in_channels, kernel_size=3, padding=2, dilation=2, groups=in_channels, bias=False
            )
            self.edge_out = nn.Sequential(
                nn.GroupNorm(num_groups=gn_in, num_channels=in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=gn_in, num_channels=in_channels),
            )
            self.edge_gamma = nn.Parameter(torch.zeros(1, in_channels, 1, 1))

            self.fallback_wall_gate = nn.Sequential(
                nn.Conv2d(in_channels, gate_mid, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=gn_gate, num_channels=gate_mid),
                nn.ReLU(inplace=True),
                nn.Conv2d(gate_mid, 1, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )

            self.ctx_norms = nn.ModuleList([
                nn.Sequential(
                    nn.GroupNorm(num_groups=_gn_groups(ch, 16), num_channels=ch),
                    nn.ReLU(inplace=True),
                )
                for ch in context_channels
            ])
            self.ctx_linears = nn.ModuleList([
                nn.Linear(ch * 2, ctx_dim) for ch in context_channels
            ])
            self.class_protos = nn.Parameter(torch.randn(num_classes, ctx_dim) * 0.05)

            self.precls_conv = nn.Sequential(
                nn.GroupNorm(num_groups=gn_in, num_channels=in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, precls_dim, kernel_size=1, bias=True),
            )
            self.controller_shared = nn.Sequential(
                nn.Linear(ctx_dim * 2, ctx_dim),
                nn.ReLU(inplace=True),
            )
            self.controller_l1 = nn.Linear(ctx_dim, precls_dim * precls_dim + precls_dim)
            self.controller_l2 = nn.Linear(ctx_dim, precls_dim + 1)
            nn.init.zeros_(self.controller_l2.weight)
            nn.init.zeros_(self.controller_l2.bias)

    def _pool_wall_peak_mean(
        self,
        feat: torch.Tensor,
        norm: nn.Module,
        proj: nn.Linear,
        w_wall_fp32: torch.Tensor,
    ) -> torch.Tensor:
        h = norm(feat)
        h_fp32 = h.float()
        w_s = F.adaptive_avg_pool2d(w_wall_fp32, h.shape[2:])
        denom = w_s.sum(dim=(2, 3)).clamp_min(1e-3)
        mu_wall = (h_fp32 * w_s).sum(dim=(2, 3)) / denom
        max_wall = (h_fp32 * w_s).amax(dim=(2, 3))
        summary = torch.cat((mu_wall, (max_wall - mu_wall).clamp_min(0.0)), dim=1)
        return proj(summary.to(feat.dtype))

    def forward(
        self,
        d4: torch.Tensor,
        static_head: nn.Module,
        context_feats: tuple[torch.Tensor, ...],
        wall_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ms_edge = self.edge_out(self.edge_local(d4) + self.edge_dilated(d4))
        d4_ref = F.relu(d4 + self.edge_gamma * ms_edge, inplace=True)
        base_logits = static_head(d4_ref)

        learned_wall = self.fallback_wall_gate(d4_ref.detach())
        if wall_mask is not None:
            w_wall_fp32 = (0.8 * wall_mask.detach().float() + 0.2 * learned_wall.float()).clamp(1e-3, 1.0)
        else:
            w_wall_fp32 = learned_wall.float().clamp(1e-3, 1.0)

        slice_ctx = sum(
            self._pool_wall_peak_mean(feat, norm, proj, w_wall_fp32)
            for feat, norm, proj in zip(context_feats, self.ctx_norms, self.ctx_linears)
        ) / len(self.ctx_linears)

        b = d4.shape[0]
        k = self.num_classes
        p = self.precls_dim

        s_exp = slice_ctx.unsqueeze(1).expand(b, k, self.ctx_dim)
        c_exp = self.class_protos.unsqueeze(0).expand(b, k, self.ctx_dim)
        cond = self.controller_shared(torch.cat((s_exp, c_exp), dim=-1))

        l1_params = self.controller_l1(cond).float()
        l2_params = self.controller_l2(cond).float()
        w1 = l1_params[..., : p * p].reshape(b, k, p, p)
        b1 = l1_params[..., p * p :]
        w2 = l2_params[..., :p]
        b2 = l2_params[..., p]

        precls = self.precls_conv(d4_ref).float()
        h1 = F.relu(torch.einsum("bchw,bkdc->bkdhw", precls, w1) + b1[:, :, :, None, None], inplace=True)
        dyn_logits = torch.einsum("bkdhw,bkd->bkhw", h1, w2) + b2[:, :, None, None]
        return base_logits + dyn_logits.to(base_logits.dtype)
