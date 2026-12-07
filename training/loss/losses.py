"""Training objective for SplitFuse."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

LOSS_PROTOCOL_VERSION = 4
# These settings also identify the objective when resuming a run.
LOSS_DEFAULTS = {
    "ce_weight": 0.4, "dice_weight": 0.6,
    "ce_class_weights": [0.85, 1.05, 0.85, 1.15],
    "dice_class_weights": [0.5, 1.1, 0.82, 1.1],
    "hier_dice_weight": 0.25, "ring_tversky_beta": 0.60, "aar_tversky_beta": 0.42,
    "boundary_dt_weight": 0.0, "boundary_dt_power": 2.0,
    "boundary_dt_scales": [12.0, 14.5, 16.0],
    "boundary_dt_max_steps": 48, "boundary_dt_empty_val": 1.5,
    "mod_aux_weight": 0.25, "mod_contrast_weight": 0.0,
}


def _octagonal_outside_dist(
    mask: torch.Tensor,
    max_steps: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch octagonal approximation to 2D outside Euclidean distance (zero CPU sync).

    Returns ``(dist, has_fg)`` where ``dist`` is in ``[0, max_steps]`` (0 inside ``mask``)
    and ``has_fg`` has shape ``(B, C, 1, 1)`` indicating non-empty masks.
    """
    with torch.no_grad():
        m = mask.float()
        has_fg = (m.flatten(2).sum(dim=2) > 0).unsqueeze(-1).unsqueeze(-1)
        cur = m
        dist = torch.zeros_like(m)
        for step in range(max_steps):
            dist = dist + (1.0 - cur)
            if step % 2 == 0:
                cur = F.max_pool2d(cur, kernel_size=3, stride=1, padding=1)
            else:
                padded = F.pad(cur, (1, 1, 1, 1), mode="constant", value=0.0)
                cur = torch.maximum(
                    cur,
                    torch.maximum(
                        torch.maximum(padded[:, :, :-2, 1:-1], padded[:, :, 2:, 1:-1]),
                        torch.maximum(padded[:, :, 1:-1, :-2], padded[:, :, 1:-1, 2:]),
                    ),
                )
        return dist, has_fg


def _octagonal_outside_dt(
    mask: torch.Tensor,
    max_steps: int = 32,
    d_scale: float | torch.Tensor = 16.0,
    power: float = 2.0,
    empty_val: float | torch.Tensor = 1.0,
    margin: float | torch.Tensor = 0.0,
    max_norm: float | None = None,
) -> torch.Tensor:
    """Weighted outside distance map with optional dead-zone margin and norm clamp."""
    dist, has_fg = _octagonal_outside_dist(mask, max_steps=max_steps)
    eff_dist = (dist - margin).clamp_min(0.0)
    scale = d_scale if isinstance(d_scale, torch.Tensor) else float(d_scale)
    norm_dist = eff_dist / scale
    if max_norm is not None:
        norm_dist = norm_dist.clamp(max=float(max_norm))
    weight_map = norm_dist.pow(float(power))
    if isinstance(empty_val, torch.Tensor):
        empty_map = empty_val.to(device=weight_map.device, dtype=weight_map.dtype).expand_as(weight_map)
    else:
        empty_map = torch.full_like(weight_map, float(empty_val))
    return torch.where(has_fg, weight_map, empty_map)


class SegmentationLoss(nn.Module):
    """The SplitFuse objective for four canonical myocardial tissue classes."""

    def __init__(self, **settings):
        super().__init__()
        unknown = set(settings) - LOSS_DEFAULTS.keys()
        if unknown:
            raise ValueError(f"Unknown loss settings: {sorted(unknown)}")
        for key, value in (LOSS_DEFAULTS | settings).items():
            setattr(self, key, value)
        for key in ("ce_weight", "dice_weight", "hier_dice_weight", "boundary_dt_weight",
                    "boundary_dt_empty_val", "mod_aux_weight", "mod_contrast_weight"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        for weights in (self.ce_class_weights, self.dice_class_weights):
            if len(weights) != 4 or any(not math.isfinite(x) or x < 0 for x in weights) or sum(weights) <= 0:
                raise ValueError("Class weights must be four finite, nonnegative values with a positive sum")
        if not (0 < self.aar_tversky_beta < 1 and 0 < self.ring_tversky_beta < 1):
            raise ValueError("Tversky beta must be strictly between zero and one")
        if len(self.boundary_dt_scales) != 3 or any(not math.isfinite(v) or v <= 0 for v in self.boundary_dt_scales):
            raise ValueError("Boundary scales must be three positive finite values")
        if not math.isfinite(self.boundary_dt_power) or self.boundary_dt_power <= 0 or self.boundary_dt_max_steps < 1:
            raise ValueError("Boundary power and number of steps must be positive")

    @classmethod
    def from_args(cls, args):
        return cls(**{name: getattr(args, name) for name in LOSS_DEFAULTS})

    @staticmethod
    def _aux_ce_dice(logits: torch.Tensor, target: torch.Tensor, class_weights: tuple[float, ...]) -> torch.Tensor:
        logits_f = logits.float()
        target_l = target.long()
        ce = F.cross_entropy(logits_f, target_l)
        probs = logits_f.softmax(1)
        dice_sum = 0.0
        n_cls = len(class_weights)
        for c, w in enumerate(class_weights):
            p = probs[:, c]
            y = (target_l == c).float()
            inter = 2.0 * (p * y).sum() + 1e-5
            denom = p.square().sum() + y.sum() + 1e-5
            dice_sum = dice_sum + w * (1.0 - inter / denom)
        dice = dice_sum / n_cls
        return 0.4 * ce + 0.6 * dice

    @staticmethod
    def _proto_nce_scale(
        feat: torch.Tensor,
        raw_masks: torch.Tensor,
        protos: torch.Tensor,
        temperature: float = 0.10,
    ) -> torch.Tensor:
        """100% GPU-vectorized, class-balanced prototype InfoNCE (zero torch.nonzero / zero CPU sync).

        Args:
            feat: Spatial embeddings of shape (B, D, H_s, W_s).
            raw_masks: Mutually exclusive full-res binary masks (B, K, H, W) in {0, 1}.
                       Pixels outside the valid region (e.g. background for intra-ring branches)
                       have raw_masks.sum(dim=1) == 0 and are automatically excluded.
            protos: Learnable class prototypes of shape (K, D).
            temperature: Softmax temperature (default: 0.10).
        """
        _, _, hs, ws = feat.shape
        k = protos.shape[0]
        with torch.no_grad():
            purity = F.adaptive_avg_pool2d(raw_masks.float(), (hs, ws))  # (B, K, hs, ws)
            max_pur, cls_idx = purity.max(dim=1)  # (B, hs, ws)
            # Require >= 0.75 block purity for majority reference class (0) and >= 0.50 for lesion classes
            thresh = torch.where(cls_idx == 0, 0.75, 0.50)
            valid = max_pur >= thresh  # (B, hs, ws)
            valid_oh = (
                F.one_hot(cls_idx, num_classes=k).permute(0, 3, 1, 2).float()
                * valid.unsqueeze(1).float()
            )  # (B, K, hs, ws)
            cls_cnt = valid_oh.sum(dim=(0, 2, 3))  # (K,)
            has_cls = (cls_cnt > 0).float()  # (K,)

        z = F.normalize(feat.float(), p=2, dim=1, eps=1e-6)  # (B, D, hs, ws)
        p = F.normalize(protos.float(), p=2, dim=1, eps=1e-6)  # (K, D)

        # 1. Class-balanced pixel-to-prototype InfoNCE
        logits_p = torch.einsum("bdhw,kd->bkhw", z, p) / temperature  # (B, K, hs, ws)
        log_prob = F.log_softmax(logits_p, dim=1)
        nll_per_cls = -(valid_oh * log_prob).sum(dim=(0, 2, 3)) / cls_cnt.clamp_min(1.0)
        pixel_loss = (nll_per_cls * has_cls).sum() / has_cls.sum().clamp_min(1.0)

        # 2. Batch-centroid-to-prototype InfoNCE (anchors prototypes & prevents collapse)
        cls_sum = torch.einsum("bkhw,bdhw->kd", valid_oh, z)
        cls_mean = F.normalize(cls_sum / cls_cnt.clamp_min(1.0).unsqueeze(1), p=2, dim=1, eps=1e-6)
        logits_c = torch.matmul(cls_mean, p.T) / temperature  # (K, K)
        cent_nll = -F.log_softmax(logits_c, dim=1).diagonal()
        cent_loss = (cent_nll * has_cls).sum() / has_cls.sum().clamp_min(1.0)

        zero_anchor = (feat.float().sum() + protos.float().sum()) * 0.0
        return 0.5 * pixel_loss + 0.5 * cent_loss + zero_anchor

    def _compute_proto_phys_v2_contrastive(
        self,
        mod_aux: dict,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized physics-consistent prototype alignment across modalities and fused decoder.

        Strictly respects CMR sequence physics:
          - CINE:  {0} (bg) vs {1,2,3} (myocardial ring)
          - PSIR:  {1,2} (nulled non-scar myo) vs {3} (hyper-enhanced scar) inside ring
          - T2w:   {1} (normal myo) vs {2,3} (high-water AAR / edema-inclusive) inside ring
          - Fused: {1} (normal myo) vs {2} (pure edema) vs {3} (scar) inside ring
        """
        t = target.long()
        masks_cine = torch.stack((t == 0, t > 0), dim=1).float()
        masks_psir = torch.stack(((t == 1) | (t == 2), t == 3), dim=1).float()
        masks_t2w = torch.stack((t == 1, (t == 2) | (t == 3)), dim=1).float()
        masks_fused = torch.stack((t == 1, t == 2, t == 3), dim=1).float()

        branches = [
            ("emb_cine", "protos_cine", masks_cine),
            ("emb_psir", "protos_psir", masks_psir),
            ("emb_t2w", "protos_t2w", masks_t2w),
        ]
        if "emb_fused" in mod_aux and "protos_fused" in mod_aux:
            branches.append(("emb_fused", "protos_fused", masks_fused))

        total = torch.tensor(0.0, device=target.device, dtype=torch.float32)
        active_branches = 0
        for emb_key, proto_key, masks in branches:
            if emb_key not in mod_aux or proto_key not in mod_aux:
                continue
            embeds = mod_aux[emb_key]
            protos_all = mod_aux[proto_key]
            b_loss = sum(
                self._proto_nce_scale(feat, masks, protos_all[s_idx], temperature=0.10)
                for s_idx, feat in enumerate(embeds)
            ) / max(len(embeds), 1)
            total = total + b_loss
            active_branches += 1
        return total / max(active_branches, 1)


    def forward(self, output, target):
        if isinstance(output, dict):
            logits, mod_aux = output["logits"], output["mod_aux"]
        else:
            logits, mod_aux = output, None
        target = target.long()
        weights = torch.as_tensor(self.ce_class_weights, device=logits.device, dtype=torch.float32)
        pixel_loss = F.cross_entropy(logits.float(), target, weight=weights, reduction="none")
        denominator = weights[target].flatten(1).sum(1)
        ce = (pixel_loss.flatten(1).sum(1) / denominator.masked_fill(denominator == 0, 1)).mean()

        probs = logits.float().softmax(1)
        labels = F.one_hot(target, 4).movedim(-1, 1).float()
        dice = 0.0
        for i, weight in enumerate(self.dice_class_weights):
            score, label = probs[:, i], labels[:, i]
            intersect = torch.sum(score * label)
            denominator = torch.sum(score * score) + torch.sum(label * label)
            dice = dice + (1 - (2 * intersect + 1e-5) / (denominator + 1e-5)) * weight
        dice = dice / 4

        hier_loss = boundary_loss = aux_loss = proto_loss = probs.new_zeros(())
        if self.hier_dice_weight > 0 or self.boundary_dt_weight > 0:
            # Ring, edema-inclusive and scar. Complementary class sums retain precision under AMP.
            p_pos = torch.stack((probs[:, 1] + probs[:, 2] + probs[:, 3], probs[:, 2] + probs[:, 3], probs[:, 3]), dim=1)
            p_neg = torch.stack((probs[:, 0], probs[:, 0] + probs[:, 1], probs[:, 0] + probs[:, 1] + probs[:, 2]), dim=1)
            y_pos = torch.stack((target > 0, (target == 2) | (target == 3), target == 3), dim=1).float()
            region_weights = probs.new_tensor((0.30, 0.35, 0.35))
            region_weights = region_weights / region_weights.sum()

            if self.hier_dice_weight > 0:
                def region_loss(i, beta):
                    pred, label = p_pos[:, i], y_pos[:, i]
                    tp = (pred * label).sum()
                    if abs(beta - 0.5) < 1e-6:
                        return 1 - (2 * tp + 1e-5) / (pred.square().sum() + label.sum() + 1e-5)
                    fp = (pred * (1 - label)).sum()
                    fn = (p_neg[:, i] * label).sum()
                    return 1 - (tp + 1e-5) / (tp + (1 - beta) * fp + beta * fn + 1e-5)

                hier = torch.stack((region_loss(0, self.ring_tversky_beta),
                                    region_loss(1, self.aar_tversky_beta), region_loss(2, 0.5)))
                hier_loss = (hier * region_weights).sum()

            if self.boundary_dt_weight > 0:
                pred_cls = logits.detach().argmax(1)
                pred_pos = torch.stack((pred_cls > 0, (pred_cls == 2) | (pred_cls == 3), pred_cls == 3), dim=1).float()
                scales = probs.new_tensor(self.boundary_dt_scales).view(1, 3, 1, 1)
                distances = _octagonal_outside_dt(
                    torch.cat((y_pos, pred_pos), dim=1), max_steps=self.boundary_dt_max_steps,
                    d_scale=torch.cat((scales, scales), dim=1), power=self.boundary_dt_power,
                    empty_val=self.boundary_dt_empty_val,
                )
                err = (1 - y_pos) * p_pos.square() * distances[:, :3] + y_pos * p_neg.square() * distances[:, 3:]
                fg_denom = y_pos.sum(dim=(0, 2, 3)) + p_pos.detach().sum(dim=(0, 2, 3)) + 1.0
                boundary_loss = ((err.sum(dim=(0, 2, 3)) / fg_denom) * region_weights).sum()

        if mod_aux is not None:
            if self.mod_aux_weight > 0:
                t_ring = (target > 0).long()
                aux_terms = []
                if "aux_cine" in mod_aux:
                    aux_terms.append(self._aux_ce_dice(mod_aux["aux_cine"], t_ring, (0.5, 1.0)))
                if "aux_psir" in mod_aux:
                    t_psir = torch.where(target == 3, 2, t_ring)
                    aux_terms.append(self._aux_ce_dice(mod_aux["aux_psir"], t_psir, (0.5, 1.0, 1.15)))
                if "aux_t2w" in mod_aux:
                    t_t2w = torch.where((target == 2) | (target == 3), 2, (target == 1).long())
                    aux_terms.append(self._aux_ce_dice(mod_aux["aux_t2w"], t_t2w, (0.5, 1.1, 1.1)))
                if aux_terms:
                    aux_loss = sum(aux_terms) / len(aux_terms)
            if self.mod_contrast_weight > 0 and any(
                k in mod_aux for k in ("emb_cine", "emb_psir", "emb_t2w", "emb_fused")
            ):
                proto_loss = self._compute_proto_phys_v2_contrastive(mod_aux, target)

        total = ce * self.ce_weight + dice * self.dice_weight
        if self.hier_dice_weight > 0:
            total = total + self.hier_dice_weight * hier_loss
        if self.boundary_dt_weight > 0:
            total = total + self.boundary_dt_weight * boundary_loss
        if self.mod_aux_weight > 0:
            total = total + self.mod_aux_weight * aux_loss
        if self.mod_contrast_weight > 0:
            total = total + self.mod_contrast_weight * proto_loss
        return {"loss": total, "ce": ce, "dice_loss": dice, "hier_dice_loss": hier_loss,
                "boundary_dt_loss": boundary_loss, "mod_aux_loss": aux_loss, "mod_contrast_loss": proto_loss}
