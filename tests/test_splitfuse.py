"""Guard the fixed architecture and its original checkpoint interface."""

import pytest
import torch

from training.models import SplitFuse, canonical_model_config, model_from_config
from training.train import model_config_from_args, parse_args


def test_official_config_builds_fixed_splitfuse():
    args, merged = parse_args([])
    model = model_from_config(model_config_from_args(args, merged))
    assert isinstance(model, SplitFuse)
    assert model.config.model_name == "SplitFuse"
    assert len(model.state_dict()) == 1012
    assert sum(p.numel() for p in model.parameters()) == 22_830_666

    model.eval()
    image = torch.zeros(1, 1, 32, 32)
    with torch.inference_mode():
        logits = model(image, image, image)
    assert logits.shape == (1, 4, 32, 32)
    assert torch.isfinite(logits).all()


def test_legacy_metadata_selects_only_original_split_a():
    legacy = {
        "architecture": "lightweight_m2_plus", "model_name": "SplitA-FullRes-M2Plus",
        "encoder_mode": "split_early", "decoder_mode": "full_res_residual",
        "bottleneck_fusion": "multiscale_contrast", "skip_fusion": "norm_contrast_anat_mean",
        "head_mode": "wall_dynamic_cond", "sspanet_gate": "optimized",
        "use_skip_gates": True, "use_film": True, "use_cross_attention": False,
        "use_modality_aux": True, "use_modality_contrast": True,
    }
    assert canonical_model_config(legacy).model_name == "SplitFuse"
    with pytest.raises(ValueError, match="original SplitA"):
        canonical_model_config(dict(legacy, model_name="OtherBaseline"))
    with pytest.raises(ValueError, match="Checkpoint settings differ"):
        canonical_model_config(dict(legacy, encoder_mode="shared"))
