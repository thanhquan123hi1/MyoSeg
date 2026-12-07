"""SplitFuse for aligned CINE, PSIR/LGE and T2w slices."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from training.models.backbones.resnet_v2 import (
    CANONICAL_MODALITIES,
    SplitEarlySharedDeepResNetV2,
    normalize_modalities,
)
from training.models.modules.bottleneck import MultiScaleSymmetricContrastBottleneck
from training.models.modules.decoder import (
    ModalityPriorAuxHeads, ResidualFullConvDecoderBlock, WallMaskedDynamicHead,
)
from training.models.modules.fusion import AnatMeanNormalizedContrastSkipFusion, SSPA_AttentionGate
from training.models.modules.sspanet import OptimizedSSPANet


class SplitFuse(nn.Module):
    """Split-early encoder, four skip fusions and a full-resolution dynamic head."""

    def __init__(
        self,
        *,
        gradient_checkpointing=False,
        use_prior_guidance=True,
        active_modalities=CANONICAL_MODALITIES,
        use_split_early=True,
        use_fullres_stem=True,
        use_contrast_bottleneck=True,
        use_contrast_skip=True,
        use_modality_prior=True,
        use_dynamic_head=True,
    ):
        super().__init__()
        self.use_split_early = bool(use_split_early)
        self.use_fullres_stem = bool(use_fullres_stem)
        self.use_contrast_bottleneck = bool(use_contrast_bottleneck)
        self.use_contrast_skip = bool(use_contrast_skip)
        self.use_modality_prior = bool(use_modality_prior)
        self.use_dynamic_head = bool(use_dynamic_head)
        self.use_prior_guidance = bool(use_prior_guidance) and self.use_modality_prior
        self.active_modalities = normalize_modalities(active_modalities)
        self.encoder = SplitEarlySharedDeepResNetV2(
            block_units=(3, 4, 9), width_factor=1.0,
            gradient_checkpointing=gradient_checkpointing,
            modalities=self.active_modalities,
            use_film=self.use_split_early,
            use_split_early=self.use_split_early,
            use_fullres_stem=self.use_fullres_stem,
        )
        for mod in CANONICAL_MODALITIES:
            setattr(
                self,
                f"sspanet_{mod}",
                (OptimizedSSPANet(1024, reduction_ratio=16)
                 if (self.use_contrast_bottleneck and mod in self.active_modalities) else None),
            )

        # The shared aliases are part of the original SplitA state dictionary.
        self.cross_attention = MultiScaleSymmetricContrastBottleneck(
            1024, 256, 512,
            modalities=self.active_modalities,
            use_contrast=self.use_contrast_bottleneck,
        )
        self.cross_fusion = self.cross_attention
        skip_channels = (512, 256, 64, 32) if self.use_fullres_stem else (512, 256, 64)
        if self.use_contrast_skip:
            self.skip_fusions = nn.ModuleList(
                AnatMeanNormalizedContrastSkipFusion(c, modalities=self.active_modalities)
                for c in skip_channels
            )
            self.gate_skip0 = SSPA_AttentionGate(512, 512, 32)
            self.gate_skip1 = SSPA_AttentionGate(256, 256, 16)
            self.gate_skip2 = SSPA_AttentionGate(64, 128, 16)
            self.gate_skip3 = SSPA_AttentionGate(32, 64, 16) if self.use_fullres_stem else None
        else:
            self.skip_fusions = None
            self.gate_skip0 = None
            self.gate_skip1 = None
            self.gate_skip2 = None
            self.gate_skip3 = None

        self.dec1 = ResidualFullConvDecoderBlock(512, 512, 256)
        self.dec2 = ResidualFullConvDecoderBlock(256, 256, 128)
        self.dec3 = ResidualFullConvDecoderBlock(128, 64, 64)
        self.dec4 = ResidualFullConvDecoderBlock(64, 32 if self.use_fullres_stem else 0, 64)
        self.decoder = nn.ModuleList([self.dec1, self.dec2, self.dec3, self.dec4])
        self.head = nn.Conv2d(64, 4, kernel_size=1)
        self.segmentation_head = self.head
        self.dynamic_head = (
            WallMaskedDynamicHead(64, 4, (512, 256, 128, 64))
            if self.use_dynamic_head
            else None
        )
        self.mod_aux = (
            ModalityPriorAuxHeads(
                skip_channels,
                (256, 128, 64, 64),
                use_contrast=True,
                modalities=self.active_modalities,
            )
            if self.use_modality_prior
            else None
        )

    def load_pretrained_encoders(self, path):
        self.encoder.load_from_transunet(path)

    def _validate_inputs(self, images):
        if len(images) != len(self.active_modalities):
            raise ValueError(
                f"Expected {len(self.active_modalities)} modality tensors for {self.active_modalities}, got {len(images)}"
            )
        ref = images[0]
        labels = {"cine": "CINE", "psir": "PSIR", "t2w": "T2w"}
        for mod, image in zip(self.active_modalities, images):
            name = labels[mod]
            if image.ndim != 4 or image.shape[1] not in (1, 3):
                raise ValueError(f"{name} must have shape (B,1,H,W) or (B,3,H,W)")
            if not image.is_floating_point():
                raise TypeError(f"{name} must be floating point")
            if image.shape[0] != ref.shape[0] or image.shape[2:] != ref.shape[2:]:
                raise ValueError("All modalities must have aligned batch and spatial dimensions")
            if image.device != ref.device or image.dtype != ref.dtype:
                raise ValueError("All modalities must have the same device and dtype")
        if any(size < 32 or size % 16 for size in ref.shape[2:]):
            raise ValueError("Input H and W must be >=32 and divisible by 16")

    def forward(self, *images):
        self._validate_inputs(images)
        target_hw = images[0].shape[2:]
        feats_by_mod = {}
        skips_by_mod = {}
        for mod, image in zip(self.active_modalities, images):
            feat, skips = self.encoder.forward_modality(image, mod)
            sspa = getattr(self, f"sspanet_{mod}")
            feats_by_mod[mod] = sspa(feat) if sspa is not None else feat
            skips_by_mod[mod] = skips

        fused = self.cross_attention(*(feats_by_mod[m] for m in self.active_modalities))
        n_skips = 4 if self.use_fullres_stem else 3
        if self.skip_fusions is not None:
            fused_skips = [
                fusion(*(skips_by_mod[m][level] for m in self.active_modalities))
                for level, fusion in enumerate(self.skip_fusions)
            ]
        else:
            n_mod = len(self.active_modalities)
            fused_skips = [
                sum(skips_by_mod[m][level] for m in self.active_modalities) / n_mod
                for level in range(n_skips)
            ]
        skip0, skip1, skip2 = fused_skips[:3]
        d1 = self.dec1(fused, self.gate_skip0(skip0, g=fused) if self.gate_skip0 is not None else skip0)
        d2 = self.dec2(d1, self.gate_skip1(skip1, g=d1) if self.gate_skip1 is not None else skip1)
        d3 = self.dec3(d2, self.gate_skip2(skip2, g=d2) if self.gate_skip2 is not None else skip2)
        if self.use_fullres_stem:
            skip3 = fused_skips[3]
            d4 = self.dec4(d3, self.gate_skip3(skip3, g=d3) if self.gate_skip3 is not None else skip3)
        else:
            d4 = self.dec4(d3, None)
        if d4.shape[2:] != target_hw:
            d4 = F.interpolate(d4, size=target_hw, mode="bilinear", align_corners=False)
        if self.mod_aux is not None:
            refined, wall_mask, aux = self.mod_aux.forward_with_prior(
                d4, skips_by_mod, d2, d3, target_hw,
                use_prior_guidance=self.use_prior_guidance,
            )
        else:
            refined, wall_mask, aux = d4, None, {}
        if self.dynamic_head is not None:
            logits = self.dynamic_head(refined, self.head, (fused, d1, d2, d3), wall_mask=wall_mask)
        else:
            logits = self.head(refined)
        if self.training:
            return {"logits": logits, "mod_aux": aux}
        return logits
