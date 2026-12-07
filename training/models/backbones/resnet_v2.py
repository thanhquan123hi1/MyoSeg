"""ResNetV2 with modality-specific early stages and a shared final stage."""
from __future__ import annotations
from collections import OrderedDict
from pathlib import Path
from posixpath import join as pjoin
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def np2th(weights, conv=False):
    """Convert numpy weights to torch tensor, transposing HWIO to OIHW for conv kernels."""
    if conv:
        weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)


def _find_key(weights, key: str) -> str | None:
    """Resolve key across canonical JAX, Google ViT prefix, and Windows path separators."""
    candidates = [
        key,
        f"resnet/{key}",
        key.replace("/", "\\"),
        f"resnet\\{key.replace('/', chr(92))}",
    ]
    for cand in candidates:
        if cand in weights:
            return cand
    return None


class StdConv2d(nn.Conv2d):
    """Weight-standardized 2D convolution: W_std = (W - mean) / sqrt(var + 1e-5)."""

    def forward(self, x):
        w = self.weight
        v, m = torch.var_mean(w, dim=[1, 2, 3], keepdim=True, unbiased=False)
        w = (w - m) / torch.sqrt(v + 1e-5)
        return F.conv2d(x, w, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)


def conv3x3(cin, cout, stride=1, groups=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=3, stride=stride,
                     padding=1, bias=bias, groups=groups)


def conv1x1(cin, cout, stride=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=1, stride=stride,
                     padding=0, bias=bias)


class PreActBottleneck(nn.Module):
    """TransUNet hybrid bottleneck, retaining its historical class name.

    The source uses conv -> GroupNorm -> ReLU and a final residual ReLU,
    rather than a strict pre-activation ResNet-v2 block. Preserve this order
    for source checkpoint compatibility; the projection uses per-channel GN.
    """

    def __init__(self, cin, cout=None, cmid=None, stride=1):
        super().__init__()
        cout = cout or cin
        cmid = cmid or cout // 4

        self.gn1 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv1 = conv1x1(cin, cmid, bias=False)
        self.gn2 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv2 = conv3x3(cmid, cmid, stride, bias=False)
        self.gn3 = nn.GroupNorm(32, cout, eps=1e-6)
        self.conv3 = conv1x1(cmid, cout, bias=False)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or cin != cout:
            self.downsample = conv1x1(cin, cout, stride, bias=False)
            self.gn_proj = nn.GroupNorm(cout, cout)

    def forward(self, x):
        residual = x
        if hasattr(self, "downsample"):
            residual = self.downsample(x)
            residual = self.gn_proj(residual)

        y = self.relu(self.gn1(self.conv1(x)))
        y = self.relu(self.gn2(self.conv2(y)))
        y = self.gn3(self.conv3(y))

        y = self.relu(residual + y)
        return y

    @torch.no_grad()
    def load_from(self, weights, n_block, n_unit):
        prefix = pjoin(n_block, n_unit)

        def get_w(k, conv=False):
            actual_k = _find_key(weights, pjoin(prefix, k))
            if actual_k is None:
                raise ValueError(f"Pretrained encoder is missing {pjoin(prefix, k)}")
            return np2th(weights[actual_k], conv=conv)

        conv1_weight = get_w("conv1/kernel", conv=True)
        conv2_weight = get_w("conv2/kernel", conv=True)
        conv3_weight = get_w("conv3/kernel", conv=True)

        gn1_weight = get_w("gn1/scale")
        gn1_bias = get_w("gn1/bias")

        gn2_weight = get_w("gn2/scale")
        gn2_bias = get_w("gn2/bias")

        gn3_weight = get_w("gn3/scale")
        gn3_bias = get_w("gn3/bias")

        self.conv1.weight.copy_(conv1_weight)
        self.conv2.weight.copy_(conv2_weight)
        self.conv3.weight.copy_(conv3_weight)

        self.gn1.weight.copy_(gn1_weight.view(-1))
        self.gn1.bias.copy_(gn1_bias.view(-1))

        self.gn2.weight.copy_(gn2_weight.view(-1))
        self.gn2.bias.copy_(gn2_bias.view(-1))

        self.gn3.weight.copy_(gn3_weight.view(-1))
        self.gn3.bias.copy_(gn3_bias.view(-1))

        if hasattr(self, "downsample"):
            proj_conv_weight = get_w("conv_proj/kernel", conv=True)
            proj_gn_weight = get_w("gn_proj/scale")
            proj_gn_bias = get_w("gn_proj/bias")

            self.downsample.weight.copy_(proj_conv_weight)
            self.gn_proj.weight.copy_(proj_gn_weight.view(-1))
            self.gn_proj.bias.copy_(proj_gn_bias.view(-1))


MODALITY_ALIASES: dict[str | int, str] = {
    "cine": "cine",
    "bssfp": "cine",
    "c0": "cine",
    "0": "cine",
    0: "cine",
    "psir": "psir",
    "lge": "psir",
    "1": "psir",
    1: "psir",
    "t2w": "t2w",
    "t2": "t2w",
    "2": "t2w",
    2: "t2w",
}


CANONICAL_MODALITIES = ("cine", "psir", "t2w")
MODALITY_SAMPLE_KEYS = {"cine": "image", "psir": "image1", "t2w": "image2"}
MODALITY_DIR_NAMES = {"cine": "bSSFP", "psir": "LGE", "t2w": "T2w"}
CONTRAST_PAIRS = (("psir", "cine"), ("psir", "t2w"), ("t2w", "psir"), ("t2w", "cine"))


def normalize_modality(modality: str | int) -> str:
    """Normalize modality names and indices to standard keys: 'cine', 'psir', 't2w'."""
    if isinstance(modality, str):
        key = modality.strip().lower()
    else:
        key = modality
    return MODALITY_ALIASES.get(key, str(modality).lower())


def normalize_modalities(modalities: Any = None) -> tuple[str, ...]:
    """Validate and order an active modality subset into canonical ('cine', 'psir', 't2w') order."""
    if modalities is None:
        return CANONICAL_MODALITIES
    if isinstance(modalities, str):
        items = [part.strip() for part in modalities.replace(",", " ").split() if part.strip()]
    elif isinstance(modalities, (list, tuple)):
        items = list(modalities)
    else:
        raise ValueError("active_modalities must be a nonempty sequence of modality names")
    if not items:
        raise ValueError("active_modalities must contain at least one modality")
    seen: list[str] = []
    for item in items:
        mod = normalize_modality(item)
        if mod not in CANONICAL_MODALITIES:
            raise ValueError(f"Unknown modality {item!r}; expected a subset of {CANONICAL_MODALITIES}")
        if mod in seen:
            raise ValueError(f"Duplicate modality {mod!r} in active_modalities")
        seen.append(mod)
    return tuple(m for m in CANONICAL_MODALITIES if m in seen)


class FiLMAdapter(nn.Module):
    """Modality-specific Feature-wise Linear Modulation (FiLM) adapter.

    Applies affine channel scaling gamma_s^m * F + beta_s^m conditioned on modality m in {'cine', 'psir', 't2w'}.
    Initialized to identity (gamma=1.0, beta=0.0) so that representations are undisturbed before fine-tuning.
    """

    def __init__(self, channels: int, modalities: tuple[str, ...] = ("cine", "psir", "t2w")):
        super().__init__()
        self.channels = channels
        self.modalities = tuple(modalities)
        self.gamma = nn.ParameterDict({
            mod: nn.Parameter(torch.ones(1, channels, 1, 1)) for mod in modalities
        })
        self.beta = nn.ParameterDict({
            mod: nn.Parameter(torch.zeros(1, channels, 1, 1)) for mod in modalities
        })

    def forward(self, x: torch.Tensor, modality: str | int) -> torch.Tensor:
        mod = normalize_modality(modality)
        gamma = self.gamma.get(mod, None)
        beta = self.beta.get(mod, None)
        if gamma is None or beta is None:
            return x
        return gamma * x + beta


class SplitEarlySharedDeepResNetV2(nn.Module):
    """Split-Early + Full-Res Stem + Shared-Deep ResNetV2-50 backbone (Direction A / SplitA).

    Eliminates early cross-modality representation interference while keeping deep semantic
    parameters regularized on small-cohort CMR benchmarks:
      1. Full-Resolution 128x128 Stems (3 independent branches): preserves 1mm boundary cues
         via two 3x3 Conv + GroupNorm + ReLU layers per modality (skip3 @ H x W).
      2. Split Early ResNetV2 Branches (3 independent branches): each modality ('cine', 'psir', 't2w')
         has its own 7x7 stride-2 stem (skip2 @ H/2), block1 (skip1 @ H/4), and block2 (skip0 @ H/8),
         all initialized directly from ImageNet-21k R50-ViT-B_16.npz weights.
      3. Shared Deep Semantic Trunk (1 shared block3 + FiLM3): shares the 9-unit 1024-ch bottleneck
         stage (~10.46M params @ H/16) with modality-specific FiLM modulation.
    """

    def __init__(
        self,
        config: Any = None,
        block_units: tuple[int, int, int] | None = None,
        width_factor: float | None = None,
        gradient_checkpointing: bool = False,
        modalities: tuple[str, ...] = ("cine", "psir", "t2w"),
        use_film: bool = True,
        use_split_early: bool = True,
        use_fullres_stem: bool = True,
    ):
        super().__init__()
        if config is not None:
            if isinstance(config, (tuple, list)) and len(config) == 3 and all(isinstance(x, int) for x in config):
                block_units = config
            elif hasattr(config, "resnet"):
                resnet_cfg = config.resnet
                if hasattr(resnet_cfg, "num_layers"):
                    block_units = resnet_cfg.num_layers
                elif isinstance(resnet_cfg, dict) and "num_layers" in resnet_cfg:
                    block_units = resnet_cfg["num_layers"]
                if hasattr(resnet_cfg, "width_factor"):
                    width_factor = resnet_cfg.width_factor
                elif isinstance(resnet_cfg, dict) and "width_factor" in resnet_cfg:
                    width_factor = resnet_cfg["width_factor"]
                gradient_checkpointing = getattr(config, "gradient_checkpointing", gradient_checkpointing)
                use_film = getattr(config, "use_film", use_film)
            elif isinstance(config, dict) and "resnet" in config:
                resnet_cfg = config["resnet"]
                block_units = resnet_cfg.get("num_layers", block_units)
                width_factor = resnet_cfg.get("width_factor", width_factor)
                gradient_checkpointing = config.get("gradient_checkpointing", gradient_checkpointing)
                use_film = config.get("use_film", use_film)

        if block_units is None:
            block_units = (3, 4, 9)
        if width_factor is None:
            width_factor = 1.0

        width = int(64 * width_factor)
        if width <= 0 or width % 32:
            raise ValueError("ResNet width must be a positive multiple of 32 for GroupNorm")
        if len(block_units) != 3 or any(n < 1 or int(n) != n for n in block_units):
            raise ValueError("ResNet requires three positive integer block counts")

        self.width = width
        self.fullres_skip_channels = max(width // 2, 16)
        self.gradient_checkpointing = gradient_checkpointing
        self.modalities = normalize_modalities(modalities)
        self.use_film = bool(use_film)
        self.use_split_early = bool(use_split_early)
        self.use_fullres_stem = bool(use_fullres_stem)

        s3_ch = self.fullres_skip_channels
        gn_s3 = min(8, s3_ch)
        num_gn_groups = min(32, width)

        def _make_stem128() -> nn.Sequential:
            return nn.Sequential(OrderedDict([
                ("conv1", nn.Conv2d(1, s3_ch, kernel_size=3, stride=1, padding=1, bias=False)),
                ("gn1", nn.GroupNorm(gn_s3, s3_ch, eps=1e-6)),
                ("relu1", nn.ReLU(inplace=True)),
                ("conv2", nn.Conv2d(s3_ch, s3_ch, kernel_size=3, stride=1, padding=1, bias=False)),
                ("gn2", nn.GroupNorm(gn_s3, s3_ch, eps=1e-6)),
                ("relu2", nn.ReLU(inplace=True)),
            ]))

        def _make_stem64() -> nn.Sequential:
            return nn.Sequential(OrderedDict([
                ("conv", StdConv2d(1, width, kernel_size=7, stride=2, bias=False, padding=3)),
                ("gn", nn.GroupNorm(num_gn_groups, width, eps=1e-6)),
                ("relu", nn.ReLU(inplace=True)),
            ]))

        def _make_early_branch() -> nn.ModuleDict:
            return nn.ModuleDict({
                "block1": nn.Sequential(OrderedDict(
                    [("unit1", PreActBottleneck(cin=width, cout=width * 4, cmid=width))] +
                    [(f"unit{i:d}", PreActBottleneck(cin=width * 4, cout=width * 4, cmid=width))
                     for i in range(2, block_units[0] + 1)],
                )),
                "block2": nn.Sequential(OrderedDict(
                    [("unit1", PreActBottleneck(cin=width * 4, cout=width * 8, cmid=width * 2, stride=2))] +
                    [(f"unit{i:d}", PreActBottleneck(cin=width * 8, cout=width * 8, cmid=width * 2))
                     for i in range(2, block_units[1] + 1)],
                )),
            })

        # 1. Full-resolution 128x128 modality stems (skip3 @ H x W)
        if self.use_fullres_stem:
            if self.use_split_early:
                for mod in self.modalities:
                    setattr(self, f"stem128_{mod}", _make_stem128())
                self.stems128 = nn.ModuleDict({mod: getattr(self, f"stem128_{mod}") for mod in self.modalities})
            else:
                self.stem128_shared = _make_stem128()
                self.stems128 = None
        else:
            self.stems128 = None

        # 2. 7x7 stride-2 stems (skip2 @ H/2 x W/2) and early stages block1 (H/4) & block2 (H/8)
        if self.use_split_early:
            for mod in self.modalities:
                setattr(self, f"stem_{mod}", _make_stem64())
            self.stems = nn.ModuleDict({mod: getattr(self, f"stem_{mod}") for mod in self.modalities})

            for mod in self.modalities:
                setattr(self, f"early_{mod}", _make_early_branch())
            self.early_trunks = nn.ModuleDict({mod: getattr(self, f"early_{mod}") for mod in self.modalities})
        else:
            self.stem_shared = _make_stem64()
            self.stems = None
            self.early_shared = _make_early_branch()
            self.early_trunks = None

        # 4. Shared max-pool + deep semantic stage block3 (H/16) + FiLM3
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)
        self.block3 = nn.Sequential(OrderedDict(
            [("unit1", PreActBottleneck(cin=width * 8, cout=width * 16, cmid=width * 4, stride=2))] +
            [(f"unit{i:d}", PreActBottleneck(cin=width * 16, cout=width * 16, cmid=width * 4))
             for i in range(2, block_units[2] + 1)],
        ))
        self.film3 = FiLMAdapter(width * 16, modalities=self.modalities) if self.use_film else None

    def _resolve_mod(self, modality_name: str | int) -> str:
        mod = normalize_modality(modality_name)
        if mod not in self.modalities:
            raise ValueError(f"Modality {modality_name!r} is not active (active={self.modalities})")
        return mod

    def _run_block(self, block, x):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward_modality(
        self, x: torch.Tensor, modality_name: str | int = "cine"
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.shape[1] > 1:
            x = x[:, :1, :, :]

        height, width = x.shape[2:]
        mod = self._resolve_mod(modality_name)

        if self.use_fullres_stem:
            s3 = self.stems128[mod](x) if self.use_split_early else self.stem128_shared(x)
        else:
            s3 = None
        s2 = self.stems[mod](x) if self.use_split_early else self.stem_shared(x)
        early = self.early_trunks[mod] if self.use_split_early else self.early_shared

        h = self.pool(s2)
        h = self._run_block(early["block1"], h)
        target_h1, target_w1 = height // 4, width // 4
        pad_h1, pad_w1 = target_h1 - h.shape[2], target_w1 - h.shape[3]
        if not (0 <= pad_h1 < 3 and 0 <= pad_w1 < 3):
            raise ValueError("Input dimensions are incompatible with the encoder skips")
        s1 = F.pad(h, (0, pad_w1, 0, pad_h1))

        h = self._run_block(early["block2"], h)
        target_h0, target_w0 = height // 8, width // 8
        pad_h0, pad_w0 = target_h0 - h.shape[2], target_w0 - h.shape[3]
        if not (0 <= pad_h0 < 3 and 0 <= pad_w0 < 3):
            raise ValueError("Input dimensions are incompatible with the encoder skips")
        s0 = F.pad(h, (0, pad_w0, 0, pad_h0))

        h = self._run_block(self.block3, h)
        if self.film3 is not None:
            h = self.film3(h, mod)

        skips = [s0, s1, s2, s3] if s3 is not None else [s0, s1, s2]
        return h, skips

    def forward(
        self, x: torch.Tensor, modality_name: str | int = "cine"
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return self.forward_modality(x, modality_name)

    def forward_multimodal(
        self, *modalities: torch.Tensor
    ) -> dict[str, tuple[torch.Tensor, list[torch.Tensor]]]:
        if len(modalities) != len(self.modalities):
            raise ValueError(f"Expected {len(self.modalities)} modalities {self.modalities}, got {len(modalities)}")
        return {
            mod: self.forward_modality(image, mod)
            for mod, image in zip(self.modalities, modalities)
        }

    @staticmethod
    def _iter_block_params(block_name: str, block: nn.Module):
        for unit_name, unit in block.named_children():
            prefix = f"{block_name}/{unit_name}"
            for i in (1, 2, 3):
                yield f"{prefix}/conv{i}/kernel", getattr(unit, f"conv{i}").weight, True
                yield f"{prefix}/gn{i}/scale", getattr(unit, f"gn{i}").weight, False
                yield f"{prefix}/gn{i}/bias", getattr(unit, f"gn{i}").bias, False
            if hasattr(unit, "downsample"):
                yield f"{prefix}/conv_proj/kernel", unit.downsample.weight, True
                yield f"{prefix}/gn_proj/scale", unit.gn_proj.weight, False
                yield f"{prefix}/gn_proj/bias", unit.gn_proj.bias, False

    def _reference_pretrained_parameters(self):
        ref_early = self.early_trunks[self.modalities[0]] if self.use_split_early else self.early_shared
        yield from self._iter_block_params("block1", ref_early["block1"])
        yield from self._iter_block_params("block2", ref_early["block2"])
        yield from self._iter_block_params("block3", self.block3)

    def validate_pretrained(self, weights):
        """Check all required JAX trunk keys and shapes before modifying any branch."""
        for key, parameter, is_conv in self._reference_pretrained_parameters():
            actual_key = _find_key(weights, key)
            if actual_key is None:
                raise ValueError(f"Pretrained encoder is missing {key}")
            tensor = np2th(weights[actual_key], conv=is_conv)
            if not is_conv:
                tensor = tensor.reshape(-1)
            if tensor.shape != parameter.shape:
                raise ValueError(
                    f"Pretrained {key}: expected {tuple(parameter.shape)}, "
                    f"got {tuple(tensor.shape)}"
                )
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Pretrained encoder contains non-finite values: {key}")

    @torch.no_grad()
    def load_from(self, weights):
        """Load pretrained JAX TransUNet weights into active early branches, stems, and shared block3."""
        self.validate_pretrained(weights)
        early_branches = self.early_trunks.values() if self.use_split_early else (self.early_shared,)
        for early in early_branches:
            for block_name in ("block1", "block2"):
                for key, parameter, is_conv in self._iter_block_params(block_name, early[block_name]):
                    actual_key = _find_key(weights, key)
                    tensor = np2th(weights[actual_key], conv=is_conv)
                    parameter.copy_(tensor if is_conv else tensor.reshape(-1))

        for key, parameter, is_conv in self._iter_block_params("block3", self.block3):
            actual_key = _find_key(weights, key)
            tensor = np2th(weights[actual_key], conv=is_conv)
            parameter.copy_(tensor if is_conv else tensor.reshape(-1))

        stem_branches = self.stems.values() if self.use_split_early else (self.stem_shared,)
        root_key = _find_key(weights, "conv_root/kernel")
        if root_key is not None:
            w_root = np2th(weights[root_key], conv=True)
            if w_root.ndim == 4 and w_root.shape[1] == 3:
                w_stem = w_root.mean(dim=1, keepdim=True)
                for stem in stem_branches:
                    if stem.conv.weight.shape == w_stem.shape:
                        stem.conv.weight.copy_(w_stem)

        gn_scale_key = _find_key(weights, "gn_root/scale")
        gn_bias_key = _find_key(weights, "gn_root/bias")
        if gn_scale_key is not None and gn_bias_key is not None:
            gn_scale = np2th(weights[gn_scale_key]).view(-1)
            gn_bias = np2th(weights[gn_bias_key]).view(-1)
            for stem in stem_branches:
                if stem.gn.weight.shape == gn_scale.shape:
                    stem.gn.weight.copy_(gn_scale)
                    stem.gn.bias.copy_(gn_bias)

    def load_from_transunet(self, weights_path_or_dict):
        if isinstance(weights_path_or_dict, (str, Path)):
            path = Path(weights_path_or_dict)
            if not path.is_file():
                raise FileNotFoundError(f"Encoder checkpoint does not exist: {path}")
            with np.load(path, allow_pickle=False) as weights:
                self.load_from(weights)
        else:
            self.load_from(weights_path_or_dict)
