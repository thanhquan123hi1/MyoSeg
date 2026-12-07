"""SplitFuse model construction and compatibility with original SplitA checkpoints."""
from ml_collections import ConfigDict

from training.models.backbones.resnet_v2 import CANONICAL_MODALITIES, normalize_modalities
from training.models.splitfuse import SplitFuse


ARCH_ABLATION_FLAGS = (
    "use_split_early",
    "use_fullres_stem",
    "use_contrast_bottleneck",
    "use_contrast_skip",
    "use_modality_prior",
    "use_dynamic_head",
)


def canonical_model_config(config):
    """Validate architecture metadata before constructing the network."""
    architecture = config.get("architecture")
    if architecture == "lightweight_m2_plus":
        if config.get("model_name") != "SplitA-FullRes-M2Plus":
            raise ValueError("Expected the original SplitA-FullRes-M2Plus checkpoint")
        legacy = {
            "encoder_mode": "split_early", "decoder_mode": "full_res_residual",
            "bottleneck_fusion": "multiscale_contrast", "skip_fusion": "norm_contrast_anat_mean",
            "head_mode": "wall_dynamic_cond", "sspanet_gate": "optimized",
            "use_skip_gates": True, "use_film": True, "use_cross_attention": False,
            "use_modality_aux": True, "use_modality_contrast": True,
        }
        if any(config.get(key) != value for key, value in legacy.items()):
            raise ValueError("Checkpoint settings differ from the SplitFuse architecture")
    elif architecture != "splitfuse" or config.get("model_name") != "SplitFuse":
        raise ValueError("MyoSeg requires a SplitFuse or original SplitA-FullRes-M2Plus checkpoint")
    if config.get("n_classes", config.get("num_classes", 4)) != 4:
        raise ValueError("SplitFuse requires four canonical output classes")
    ablation_flags = {}
    for flag in ARCH_ABLATION_FLAGS:
        val = config.get(flag, True)
        if not isinstance(val, bool):
            raise ValueError(f"Model configuration {flag} must be a boolean")
        ablation_flags[flag] = val
    active_modalities = list(normalize_modalities(config.get("active_modalities", CANONICAL_MODALITIES)))
    use_prior_guidance = bool(config.get("use_prior_guidance", True)) and ablation_flags["use_modality_prior"]
    return ConfigDict({
        "architecture": "splitfuse", "model_name": "SplitFuse",
        "n_classes": 4,
        "gradient_checkpointing": config.get("gradient_checkpointing", False),
        "use_prior_guidance": use_prior_guidance,
        "active_modalities": active_modalities,
        **ablation_flags,
    })


def model_from_config(config, *, img_size=128, num_classes=4):
    cfg = canonical_model_config(config)
    if num_classes != 4:
        raise ValueError("SplitFuse requires four canonical output classes")
    model = SplitFuse(
        gradient_checkpointing=cfg.gradient_checkpointing,
        use_prior_guidance=cfg.use_prior_guidance,
        active_modalities=cfg.active_modalities,
        use_split_early=cfg.use_split_early,
        use_fullres_stem=cfg.use_fullres_stem,
        use_contrast_bottleneck=cfg.use_contrast_bottleneck,
        use_contrast_skip=cfg.use_contrast_skip,
        use_modality_prior=cfg.use_modality_prior,
        use_dynamic_head=cfg.use_dynamic_head,
    )
    model.config = cfg
    return model


__all__ = ["ARCH_ABLATION_FLAGS", "SplitFuse", "canonical_model_config", "model_from_config"]
