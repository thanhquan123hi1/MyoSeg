"""Batched 3D volume inference."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F


@torch.inference_mode()
def predict_volume(model, images, img_size=128, batch_size=8, device=None, amp_dtype=None):
    """Aligned H,W,D volumes -> H,W,D labels, batching adjacent slices.

    Resize images bilinearly to model grid; resize logits back before argmax.
    Each batch uses one forward pass; output masks are never filtered.
    """
    arrays = [np.asarray(value, dtype=np.float32) for value in images]
    expected_count = len(getattr(model, "active_modalities", ("cine", "psir", "t2w")))
    if (not arrays or len(arrays) != expected_count or any(a.ndim != 3 for a in arrays)
            or any(a.shape != arrays[0].shape for a in arrays)):
        raise ValueError(f"Expected {expected_count} aligned H,W,D array(s).")
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Non-finite inference inputs.")
    if batch_size < 1 or img_size < 32 or img_size % 16 or any(v < 1 for v in arrays[0].shape):
        raise ValueError("Use nonempty volumes, positive batch_size and img_size >=32 divisible by 16.")
    device = torch.device(device or next(model.parameters()).device)
    height, width, depth = arrays[0].shape
    prediction = np.empty((height, width, depth), dtype=np.uint8)
    was_training = model.training
    model.eval()
    try:
        for start in range(0, depth, batch_size):
            stop = min(start + batch_size, depth)
            inputs = [
                torch.from_numpy(np.ascontiguousarray(a[:, :, start:stop].transpose(2, 0, 1))).unsqueeze(1).to(device)
                for a in arrays
            ]
            inputs = [
                F.interpolate(x, (img_size, img_size), mode="bilinear", align_corners=False)
                if x.shape[-2:] != (img_size, img_size)
                else x
                for x in inputs
            ]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(*inputs)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite inference logits.")
            if logits.shape[-2:] != (height, width):
                logits = F.interpolate(logits.float(), (height, width), mode="bilinear", align_corners=False)
            prediction[:, :, start:stop] = logits.argmax(1).cpu().numpy().transpose(1, 2, 0)
    finally:
        model.train(was_training)
    return prediction


def main(argv=None):
    """Segment aligned NIfTI volumes on the input grid; ROI checkpoints consume the preprocessed ROI."""
    import nibabel as nib
    from ml_collections import ConfigDict
    from preprocessing.preprocessing import load_aligned_images
    from training.models import canonical_model_config, model_from_config
    from training.models.backbones.resnet_v2 import MODALITY_DIR_NAMES, normalize_modalities
    from training.trainer.trainer import load_checkpoint, resolve_device, resolve_amp, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cine", default=None, help="Aligned bSSFP NIfTI")
    parser.add_argument("--lge", default=None)
    parser.add_argument("--t2w", default=None)
    parser.add_argument("--output", required=True, help="New prediction .nii.gz path")
    parser.add_argument("--normalization", default=None, choices=("unit255", "unit", "percentile"),
                        help="Use the normalization chosen when packaging training data")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("auto", "none", "fp16", "bf16"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error("batch-size and cpu-threads must be positive")
    output = Path(args.output).resolve()
    if not (output.name.endswith(".nii.gz") or output.suffix == ".nii"):
        parser.error("output must end in .nii or .nii.gz")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    checkpoint = load_checkpoint(args.checkpoint)
    from training.dataset.benchmark_profiles import DATASET_IDS, ROI_PROFILES
    if checkpoint["args"].get("dataset_id", "myops380") not in DATASET_IDS:
        raise ValueError("Checkpoint belongs to an unsupported dataset profile")
    dataset_id = checkpoint["args"].get("dataset_id", "myops380")
    is_roi = dataset_id in ROI_PROFILES
    if is_roi and args.normalization not in (None, "unit"):
        raise ValueError("ROI volumes must already have the training export normalization in [0,1]")
    if not is_roi and args.normalization is None:
        parser.error("Specify the training --normalization for MyoPS380 NIfTI")
    args.normalization = args.normalization or "unit"
    model_cfg = canonical_model_config(checkpoint["model_config"])
    active_mods = normalize_modalities(model_cfg.active_modalities)
    cli_by_mod = {"cine": ("--cine", args.cine), "psir": ("--lge", args.lge), "t2w": ("--t2w", args.t2w)}
    missing_flags = [cli_by_mod[m][0] for m in active_mods if not cli_by_mod[m][1]]
    if missing_flags:
        parser.error(f"Checkpoint requires active modalities {list(active_mods)}; missing {', '.join(missing_flags)}")
    active_dirs = tuple(MODALITY_DIR_NAMES[m] for m in active_mods)
    paths = {MODALITY_DIR_NAMES[m]: cli_by_mod[m][1] for m in active_mods}
    images, spacing, affine, unit = load_aligned_images(paths, args.normalization, required_modalities=active_dirs)
    recorded = checkpoint.get("data_provenance", {}).get("metadata", {}).get("normalization")
    if is_roi:
        profile = ROI_PROFILES[dataset_id]
        axes = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
        if (images[active_dirs[0]].shape[:2] != (128, 128) or unit != "mm"
                or not np.allclose(spacing[:2], profile["spacing_xy"], atol=1e-5)
                or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-4)):
            raise ValueError("Expected an exported 128x128 ROI on an orthogonal 1-mm in-plane MRI grid")
    elif recorded and recorded != args.normalization:
        raise ValueError(f"Normalization differs from training: {recorded}")
    torch.set_num_threads(args.cpu_threads)
    device = resolve_device(args.device)
    amp = resolve_amp(args.amp, device)
    model = model_from_config(model_cfg, img_size=checkpoint["args"]["img_size"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    prediction = predict_volume(model, [images[m] for m in active_dirs],
                                checkpoint["args"]["img_size"], args.batch_size, device, amp)
    reference = nib.load(paths[active_dirs[0]])
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_intent("label")
    header["descrip"] = b"MyoSeg canonical: 0 background, 1 normal, 2 edema, 3 scar"
    result = nib.Nifti1Image(prediction, affine, header)
    output.parent.mkdir(parents=True, exist_ok=True)
    nib.save(result, str(output))
    write_json(output.with_suffix(output.suffix + ".json"), {
        "checkpoint": str(Path(args.checkpoint).resolve()), "normalization": args.normalization,
        "class_names": list(checkpoint["class_names"]), "shape": list(prediction.shape),
        "spatial_unit": unit, "native_spacing": spacing.tolist(),
        "affine": affine.tolist(), "inputs": {k: str(Path(v).resolve()) for k, v in paths.items()},
    })
    print(f"Saved {output} | shape={prediction.shape} | native unit={unit}")
    return output


if __name__ == "__main__":
    main()
