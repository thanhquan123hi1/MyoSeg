"""Tests for official 3-block factorial architecture ablation (C04 -> A4 Full SplitFuse) and original model parity."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from training.loss.losses import SegmentationLoss
from training.models import ARCH_ABLATION_FLAGS, SplitFuse, canonical_model_config, model_from_config
from training.predict import predict_volume
from training.train import PROJECT_ROOT, model_config_from_args, parse_args
from training.trainer.trainer import load_checkpoint, seed_everything


OFFICIAL_FACTORIAL_STAGES = [
    ("c04_only_dyn_head.yaml", 15_519_274),
    ("c06_pair_split_dyn_head.yaml", 18_470_666),
    ("c05_pair_contrast_dyn_head.yaml", 19_569_184),
    ("c07_pair_prior_dyn_head.yaml", 15_806_258),
    ("c01_no_prior.yaml", 22_540_610),
    ("c02_no_contrast.yaml", 18_760_722),
    ("c03_no_split_early.yaml", 19_856_168),
]

PROGRESSIVE_STAGES = [
    ("a0_baseline.yaml", 15_289_924),
    ("a1_plus_split_early.yaml", 18_241_316),
    ("a2_plus_contrast_fusion.yaml", 22_311_260),
    ("a3_plus_prior_guidance.yaml", 22_601_316),
]

ALL_ARCH_STAGES = OFFICIAL_FACTORIAL_STAGES + PROGRESSIVE_STAGES


def _make_synthetic_transunet_weights(model: SplitFuse) -> dict[str, np.ndarray]:
    """Build synthetic JAX-shaped R50 weights matching _reference_pretrained_parameters."""
    weights: dict[str, np.ndarray] = {}
    for key, param, is_conv in model.encoder._reference_pretrained_parameters():
        if is_conv:
            # PyTorch OIHW -> JAX HWIO
            o, i, h, w = param.shape
            weights[key] = np.ones((h, w, i, o), dtype=np.float32) * 0.01
        else:
            weights[key] = np.ones(param.shape, dtype=np.float32)
    weights["conv_root/kernel"] = np.ones((7, 7, 3, model.encoder.width), dtype=np.float32) * 0.01
    weights["gn_root/scale"] = np.ones((model.encoder.width,), dtype=np.float32)
    weights["gn_root/bias"] = np.zeros((model.encoder.width,), dtype=np.float32)
    return weights


def test_original_splitfuse_bit_exact_parity():
    """Default SplitFuse must remain bit-for-bit identical in RNG consumption, weights, and outputs."""
    seed_everything(1234, True)
    model = SplitFuse()
    rng_hash = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    sd_hash = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.state_dict().values())).hexdigest()

    assert len(model.state_dict()) == 1012
    assert sum(p.numel() for p in model.parameters()) == 22_830_666
    assert rng_hash == "cfa9ed2947cb5b19bffa0a7f3debb9fa25436f2fb4876b2de7e4a5d709003c8d"
    assert sd_hash == "79ade4ed1da4a3aaedf34253640c2bd0989cdacc70eebabaca3d5bb5b9d74da6"

    model.eval()
    x0 = torch.linspace(-1, 1, 32 * 32).reshape(1, 1, 32, 32)
    with torch.inference_mode():
        y = model(x0, x0 * 0.5, x0 * -0.5)
    out_hash = hashlib.sha256(y.numpy().tobytes()).hexdigest()
    assert out_hash == "dec26d9418d36e0627389a66c77ac9d21824654bf5c199f58339aa72a0bfcbed"


def test_existing_saved_checkpoints_load_strictly():
    """Any official checkpoint present under weights/ must still load with strict=True."""
    weights_dir = Path(PROJECT_ROOT) / "weights" / "myops380_splita"
    if not weights_dir.is_dir():
        pytest.skip("No local checkpoints directory present")
    pts = sorted(weights_dir.glob("*.pt"))
    if not pts:
        pytest.skip("No .pt checkpoints present")
    ckpt = load_checkpoint(pts[0])
    model = model_from_config(ckpt["model_config"])
    model.load_state_dict(ckpt["model"], strict=True)


@pytest.mark.parametrize("yaml_name,expected_params", ALL_ARCH_STAGES)
def test_arch_ablation_stage_train_backward_pretrained_and_eval(yaml_name: str, expected_params: int):
    yaml_path = Path(PROJECT_ROOT) / "training" / "config" / "ablation_arch" / yaml_name
    assert yaml_path.is_file()
    args, merged = parse_args(["--config", str(yaml_path)])
    mcfg = model_config_from_args(args, merged)
    model = model_from_config(mcfg)

    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == expected_params

    # Pretrained R50-ViT-B_16 loader works on both shared-early (A0) and split-early (A1..A3)
    synth_weights = _make_synthetic_transunet_weights(model)
    model.load_pretrained_encoders(synth_weights)

    # Forward + backward check: zero dead parameters
    model.train()
    torch.manual_seed(42)
    inputs = [torch.rand(2, 1, 32, 32) for _ in range(3)]
    target = torch.randint(0, 4, (2, 32, 32))
    mod_contrast_w = 0.05 if mcfg.use_modality_prior else 0.0
    criterion = SegmentationLoss(
        mod_aux_weight=args.mod_aux_weight,
        mod_contrast_weight=mod_contrast_w,
    )
    out = model(*inputs)
    losses = criterion(out, target)
    assert all(torch.isfinite(v) for v in losses.values())
    losses["loss"].backward()
    dead = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not dead, f"Dead parameters in {yaml_name}: {dead}"
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # Round-trip checkpoint reconstruction + 3D volume inference
    rebuilt = model_from_config(mcfg.to_dict())
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    vols = [np.zeros((32, 32, 2), dtype=np.float32) for _ in range(3)]
    pred = predict_volume(rebuilt, vols, img_size=32, batch_size=2, device="cpu")
    assert pred.shape == (32, 32, 2)


def test_progressive_parameter_monotonicity_and_cli_overrides():
    counts = []
    for yaml_name, _ in PROGRESSIVE_STAGES:
        yaml_path = Path(PROJECT_ROOT) / "training" / "config" / "ablation_arch" / yaml_name
        args, merged = parse_args(["--config", str(yaml_path)])
        model = model_from_config(model_config_from_args(args, merged))
        counts.append(sum(p.numel() for p in model.parameters()))
    counts.append(sum(p.numel() for p in SplitFuse().parameters()))
    assert counts == sorted(counts) and len(set(counts)) == len(counts)

    # CLI override check
    args, merged = parse_args(["--no-use-split-early", "--no-use-dynamic-head"])
    mcfg = model_config_from_args(args, merged)
    assert mcfg.use_split_early is False
    assert mcfg.use_dynamic_head is False
    assert mcfg.use_contrast_bottleneck is True

    for flag in ARCH_ABLATION_FLAGS:
        with pytest.raises(ValueError, match="boolean"):
            canonical_model_config({"architecture": "splitfuse", "model_name": "SplitFuse", flag: "bad"})
