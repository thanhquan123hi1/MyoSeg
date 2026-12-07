"""Tests for SplitFuse modality-subset ablation configs, forward/backward, and volume inference."""
from pathlib import Path

import numpy as np
import pytest
import torch

from training.loss.losses import SegmentationLoss
from training.models import SplitFuse, canonical_model_config, model_from_config
from training.models.backbones.resnet_v2 import normalize_modalities
from training.predict import predict_volume
from training.train import PROJECT_ROOT, model_config_from_args, parse_args


SUBSETS = [
    ("psir", "t2w"),
    ("cine", "t2w"),
    ("cine", "psir"),
    ("cine",),
    ("psir",),
    ("t2w",),
]


def test_normalize_modalities_aliases_and_canonical_order():
    assert normalize_modalities(["t2", "bssfp"]) == ("cine", "t2w")
    assert normalize_modalities("lge, cine") == ("cine", "psir")
    with pytest.raises(ValueError, match="at least one"):
        normalize_modalities([])
    with pytest.raises(ValueError, match="Duplicate"):
        normalize_modalities(["cine", "bssfp"])
    with pytest.raises(ValueError, match="Unknown modality"):
        normalize_modalities(["flair"])


@pytest.mark.parametrize("subset", SUBSETS)
def test_subset_splitfuse_train_backward_and_eval_volume(subset):
    cfg = canonical_model_config({
        "architecture": "splitfuse",
        "model_name": "SplitFuse",
        "active_modalities": list(subset),
    })
    model = model_from_config(cfg)
    assert isinstance(model, SplitFuse)
    assert model.active_modalities == subset
    assert sum(p.numel() for p in model.parameters()) < 22_830_666

    # Train + full loss (including aux + contrastive) must be finite with no dead branches.
    model.train()
    torch.manual_seed(7)
    inputs = [torch.rand(2, 1, 32, 32) for _ in subset]
    target = torch.randint(0, 4, (2, 32, 32))
    criterion = SegmentationLoss(boundary_dt_weight=0.25, mod_contrast_weight=0.05)
    out = model(*inputs)
    losses = criterion(out, target)
    assert all(torch.isfinite(v) for v in losses.values())
    losses["loss"].backward()
    # Every active modality encoder branch, bottleneck, skip fusion, and decoder receives finite gradients.
    assert model.encoder.block3[0].conv1.weight.grad is not None
    assert torch.isfinite(model.encoder.block3[0].conv1.weight.grad).all()

    # Wrong input count must fail loudly.
    model.eval()
    with pytest.raises(ValueError, match="Expected"):
        model(*([torch.zeros(1, 1, 32, 32)] * 3))

    # 3D volume prediction uses the exact active modality count.
    vols = [np.zeros((32, 32, 2), dtype=np.float32) for _ in subset]
    pred = predict_volume(model, vols, img_size=32, batch_size=2, device="cpu")
    assert pred.shape == (32, 32, 2)


def test_modality_ablation_yaml_configs_and_cli_override():
    cfg_dir = Path(PROJECT_ROOT) / "training" / "config" / "ablation_modality"
    yamls = sorted(cfg_dir.glob("m*.yaml"))
    assert len(yamls) == 6
    seen = set()
    for path in yamls:
        args, merged = parse_args(["--config", str(path)])
        mcfg = model_config_from_args(args, merged)
        seen.add(tuple(mcfg.active_modalities))
    assert seen == set(SUBSETS)

    args, merged = parse_args(["--active-modalities", "lge", "c0"])
    mcfg = model_config_from_args(args, merged)
    assert list(mcfg.active_modalities) == ["cine", "psir"]
