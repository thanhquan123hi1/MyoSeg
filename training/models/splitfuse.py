"""SplitFuse for aligned CINE, PSIR/LGE and T2w slices."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from training.models.backbones.resnet_v2 import SplitEarlySharedDeepResNetV2
from training.models.modules.bottleneck import MultiScaleSymmetricContrastBottleneck
from training.models.modules.decoder import (
    ModalityPriorAuxHeads, ResidualFullConvDecoderBlock, WallMaskedDynamicHead,
)
from training.models.modules.fusion import AnatMeanNormalizedContrastSkipFusion, SSPA_AttentionGate
from training.models.modules.sspanet import OptimizedSSPANet


class SplitFuse(nn.Module):
    """Split-early encoder, four skip fusions and a full-resolution dynamic head."""

    def __init__(self, *, gradient_checkpointing=False, use_prior_guidance=True):
        super().__init__()
        self.use_prior_guidance = bool(use_prior_guidance)
        self.encoder = SplitEarlySharedDeepResNetV2(
            block_units=(3, 4, 9), width_factor=1.0,
            gradient_checkpointing=gradient_checkpointing, use_film=True,
        )
        self.sspanet_cine = OptimizedSSPANet(1024, reduction_ratio=16)
        self.sspanet_psir = OptimizedSSPANet(1024, reduction_ratio=16)
        self.sspanet_t2w = OptimizedSSPANet(1024, reduction_ratio=16)

        # The shared aliases are part of the original SplitA state dictionary.
        self.cross_attention = MultiScaleSymmetricContrastBottleneck(1024, 256, 512)
        self.cross_fusion = self.cross_attention
        skip_channels = (512, 256, 64, 32)
        self.skip_fusions = nn.ModuleList(AnatMeanNormalizedContrastSkipFusion(c) for c in skip_channels)
        self.gate_skip0 = SSPA_AttentionGate(512, 512, 32)
        self.gate_skip1 = SSPA_AttentionGate(256, 256, 16)
        self.gate_skip2 = SSPA_AttentionGate(64, 128, 16)
        self.gate_skip3 = SSPA_AttentionGate(32, 64, 16)

        self.dec1 = ResidualFullConvDecoderBlock(512, 512, 256)
        self.dec2 = ResidualFullConvDecoderBlock(256, 256, 128)
        self.dec3 = ResidualFullConvDecoderBlock(128, 64, 64)
        self.dec4 = ResidualFullConvDecoderBlock(64, 32, 64)
        self.decoder = nn.ModuleList([self.dec1, self.dec2, self.dec3, self.dec4])
        self.head = nn.Conv2d(64, 4, kernel_size=1)
        self.segmentation_head = self.head
        self.dynamic_head = WallMaskedDynamicHead(64, 4, (512, 256, 128, 64))
        self.mod_aux = ModalityPriorAuxHeads(skip_channels, (256, 128, 64, 64), use_contrast=True)

    def load_pretrained_encoders(self, path):
        self.encoder.load_from_transunet(path)

    @staticmethod
    def _validate_inputs(cine, psir, t2w):
        for name, image in (("CINE", cine), ("PSIR", psir), ("T2w", t2w)):
            if image.ndim != 4 or image.shape[1] not in (1, 3):
                raise ValueError(f"{name} must have shape (B,1,H,W) or (B,3,H,W)")
            if not image.is_floating_point():
                raise TypeError(f"{name} must be floating point")
            if image.shape[0] != cine.shape[0] or image.shape[2:] != cine.shape[2:]:
                raise ValueError("All modalities must have aligned batch and spatial dimensions")
            if image.device != cine.device or image.dtype != cine.dtype:
                raise ValueError("All modalities must have the same device and dtype")
        if any(size < 32 or size % 16 for size in cine.shape[2:]):
            raise ValueError("Input H and W must be >=32 and divisible by 16")

    def forward(self, cine, psir, t2w):
        self._validate_inputs(cine, psir, t2w)
        target_hw = cine.shape[2:]
        feat_cine, skips_cine = self.encoder.forward_modality(cine, "cine")
        feat_psir, skips_psir = self.encoder.forward_modality(psir, "psir")
        feat_t2w, skips_t2w = self.encoder.forward_modality(t2w, "t2w")
        fused = self.cross_attention(
            self.sspanet_cine(feat_cine), self.sspanet_psir(feat_psir), self.sspanet_t2w(feat_t2w)
        )
        skip0, skip1, skip2, skip3 = [
            fusion(c, p, t)
            for fusion, c, p, t in zip(self.skip_fusions, skips_cine, skips_psir, skips_t2w)
        ]
        d1 = self.dec1(fused, self.gate_skip0(skip0, g=fused))
        d2 = self.dec2(d1, self.gate_skip1(skip1, g=d1))
        d3 = self.dec3(d2, self.gate_skip2(skip2, g=d2))
        d4 = self.dec4(d3, self.gate_skip3(skip3, g=d3))
        if d4.shape[2:] != target_hw:
            d4 = F.interpolate(d4, size=target_hw, mode="bilinear", align_corners=False)
        refined, wall_mask, aux = self.mod_aux.forward_with_prior(
            d4, skips_cine, skips_psir, skips_t2w, d2, d3, target_hw,
            use_prior_guidance=self.use_prior_guidance,
        )
        logits = self.dynamic_head(refined, self.head, (fused, d1, d2, d3), wall_mask=wall_mask)
        if self.training:
            return {"logits": logits, "mod_aux": aux}
        return logits
