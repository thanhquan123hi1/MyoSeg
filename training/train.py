"""Train SplitFuse on aligned cardiac MRI slices."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.config.config_utils import (
    coerce_config_to_parser_types,
    flatten_config,
    generate_run_dir,
    load_merged_config,
    resolve_training_list_dir,
)
from training.models import ARCH_ABLATION_FLAGS, canonical_model_config, model_from_config
from training.models.backbones.resnet_v2 import CANONICAL_MODALITIES, normalize_modalities
from training.loss.losses import LOSS_DEFAULTS, SegmentationLoss
from training.dataset.benchmark_profiles import DATASET_IDS, MYOPSPP_DATASET
from training.run_layout import RunLayout, is_final_checkpoint
from training.trainer.trainer import Trainer, load_checkpoint, seed_everything


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "training/config/splitfuse.yaml"),
        help="SplitFuse training configuration",
    )
    parser.add_argument(
        "--base-config",
        default=str(PROJECT_ROOT / "training" / "config" / "splitfuse.yaml"),
        help="Path to base YAML config",
    )
    parser.add_argument(
        "--data-root",
        "--data_root",
        default="data/myops380/cache",
    )
    parser.add_argument(
        "--list-dir",
        "--list_dir",
        default=str(PROJECT_ROOT / "preprocessing" / "splits" / "myops380_no_val"),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory; defaults to outputs/runs/{model_name}_seed{seed}_{YYYY-MM-DD_HHhMM}",
    )
    parser.add_argument(
        "--run-root",
        default=str(PROJECT_ROOT / "outputs" / "runs"),
        help="Root directory for automated timestamped runs",
    )
    parser.add_argument("--run-id", default=None, help="Named run directory under --run-root")
    for key, default in LOSS_DEFAULTS.items():
        option = "--" + key.replace("_", "-")
        if isinstance(default, list):
            parser.add_argument(option, type=float, nargs=len(default), default=default)
        else:
            parser.add_argument(option, type=type(default), default=default)
    parser.add_argument("--sampler", choices=("none", "rare"), default="none")
    parser.add_argument("--rare-boost", type=float, default=2.0)
    parser.add_argument("--foreground-boost", type=float, default=1.3)
    parser.add_argument("--epochs", "--max_epochs", dest="max_epochs", type=int, default=300)
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        dest="batch_size",
        type=int,
        default=16,
        help="microbatch on one device",
    )
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--lr", "--base_lr", dest="base_lr", type=float, default=0.0003333)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--img-size", "--img_size", dest="img_size", type=int, default=128)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--amp", choices=["auto", "none", "fp16", "bf16"], default="auto")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="recompute encoder blocks to reduce activation memory",
    )
    parser.add_argument(
        "--active-modalities",
        type=str,
        nargs="+",
        default=list(CANONICAL_MODALITIES),
        help="active input modalities (subset of cine, psir, t2w)",
    )
    for flag in ARCH_ABLATION_FLAGS:
        parser.add_argument(
            "--" + flag.replace("_", "-"),
            dest=flag,
            action=argparse.BooleanOptionalAction,
            default=True,
            help=f"enable/disable {flag} architectural component",
        )
    parser.add_argument("--clip-grad", type=float, default=0.0)
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=4)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    validation = parser.add_mutually_exclusive_group()
    validation.add_argument("--no-val", "--no_val", action="store_true", default=True,
                            help="MyoPS380 default: fixed 304 train / 76 test, final model/seed checkpoint only")
    validation.add_argument("--with-val", dest="no_val", action="store_false", default=argparse.SUPPRESS,
                            help="Opt into validation; supply a train/val/test --list-dir")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="held-out TRAIN patients if val.txt is absent",
    )
    parser.add_argument("--label-order", choices=["legacy", "canonical"], default="legacy")
    parser.add_argument("--dataset", dest="dataset_id", choices=DATASET_IDS, default=MYOPSPP_DATASET,
                        help="Named benchmark; MyoPS++ selects separate cache/lists/output defaults")
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="0 disables early stopping; measured in validation epochs",
    )
    parser.add_argument("--min-delta", type=float, default=0.0, help="minimum Dice gain to reset patience")
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        choices=[0],
        help="compatibility option; only 0 is supported (save final checkpoint, plus best.pt with validation)",
    )
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--resume",
        default=None,
        help="complete state from this pipeline; keep original training settings",
    )
    parser.add_argument("--pretrained", default=None, help="explicit R50-ViT-B_16.npz encoder initialization")
    parser.add_argument("--init-weights", default=None, help="checkpoint path to initialize full model weights before training")
    parser.add_argument(
        "--epochs-per-run",
        type=int,
        default=0,
        help="pause after N additional epochs while preserving the planned LR schedule",
    )
    return parser


def parse_args(argv=None):
    """Resolve base YAML < model YAML < explicit CLI, without starting training."""
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=str(PROJECT_ROOT / "training/config/splitfuse.yaml"))
    pre_parser.add_argument("--base-config", default=str(PROJECT_ROOT / "training/config/splitfuse.yaml"))
    pre_parser.add_argument("--dataset", dest="dataset_id", choices=DATASET_IDS, default=None)
    # Track explicit CLI initialization separately from YAML defaults. A resume
    # restores initialized weights/state from the checkpoint, not the source file.
    pre_parser.add_argument("--pretrained", default=None)
    pre_parser.add_argument("--init-weights", default=None)
    pre_args, _ = pre_parser.parse_known_args(argv)
    config_name = pre_args.config
    config_path = Path(config_name)
    if not config_path.is_absolute() and (PROJECT_ROOT / config_path).is_file():
        config_path = PROJECT_ROOT / config_path
    merged = load_merged_config(config_path, pre_args.base_config, dataset_id=pre_args.dataset_id)
    parser = build_parser()
    parser.set_defaults(**coerce_config_to_parser_types(flatten_config(merged), parser))
    args = parser.parse_args(argv)
    if (args.dataset_id == MYOPSPP_DATASET and args.data_root != merged["data"]["data_root"]
            and args.list_dir == merged["data"]["list_dir"]):
        args.list_dir = str(Path(args.data_root) / "lists")
    args.list_dir = resolve_training_list_dir(args.list_dir, args.dataset_id, args.no_val)
    if args.resume:
        if pre_args.pretrained is not None or pre_args.init_weights is not None:
            parser.error("--resume, --pretrained and --init-weights are mutually exclusive on the CLI")
        args.pretrained = args.init_weights = None
    if args.no_val and (args.patience != 0 or args.min_delta != 0):
        parser.error("--no-val requires patience=0 and min_delta=0")
    if args.dataset_id == MYOPSPP_DATASET and (not args.no_val or args.label_order != "canonical"):
        parser.error("MyoPS++ predicted ROI requires --no-val and canonical labels")
    if args.save_every != 0:
        parser.error("save_every must be 0: save final checkpoint, plus best.pt with validation")
    for key in ("max_epochs", "batch_size", "accum_steps", "img_size", "cpu_threads", "log_every"):
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    if args.img_size < 32 or args.img_size % 16:
        parser.error("img_size must be a multiple of 16 and >=32")
    if args.base_lr <= 0 or args.weight_decay < 0 or (not args.no_val and not 0 < args.val_fraction < 1):
        parser.error("Require lr>0, weight_decay>=0, 0<val_fraction<1")
    if any(not math.isfinite(v) for v in (args.base_lr, args.weight_decay, args.val_fraction, args.min_delta, args.clip_grad)):
        parser.error("Optimizer and validation settings must be finite")
    if min(args.num_workers, args.patience, args.min_delta, args.epochs_per_run, args.clip_grad) < 0:
        parser.error("Worker count, stopping settings and clipping must be nonnegative")
    if args.ce_weight + args.dice_weight <= 0:
        parser.error("At least one primary loss weight must be positive")
    for key in ("dice_class_weights", "ce_class_weights"):
        weights = getattr(args, key)
        if weights is not None and (len(weights) != 4 or any(not math.isfinite(v) or v < 0 for v in weights)
                                    or not math.isfinite(sum(weights)) or sum(weights) <= 0):
            parser.error(f"{key} requires four finite nonnegative weights with positive sum")
    if any(not math.isfinite(v) or v <= 0 for v in (args.rare_boost, args.foreground_boost)):
        parser.error("Sampler weights must be finite and positive")
    if sum(bool(v) for v in (args.resume, args.pretrained, args.init_weights)) > 1:
        parser.error("--resume, --pretrained and --init-weights are mutually exclusive")
    if args.run_id and (args.run_id in {".", ".."} or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in args.run_id)):
        parser.error("run-id may contain only letters, digits, dots, underscores, and hyphens")
    if args.run_id and args.output_dir not in (None, "auto"):
        parser.error("Use either --run-id or --output-dir")
    if merged["model"].get("num_classes", 4) != 4:
        parser.error("This data contract requires four canonical classes")
    try:
        args.active_modalities = list(normalize_modalities(args.active_modalities))
        canonical_model_config(merged["model"])
    except ValueError as exc:
        parser.error(str(exc))
    if args.accum_steps != 1:
        parser.error("The SplitFuse batch Dice and regional losses require accum_steps=1")
    try:
        SegmentationLoss.from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    return args, merged


def _load_initial_weights(model, path):
    """Warm-start a compatible SCAR checkpoint with canonical output semantics."""
    checkpoint = load_checkpoint(path)
    model.load_state_dict(checkpoint["model"], strict=True)
    print(f"Initialized SplitFuse from {path}: all {len(model.state_dict())} tensors loaded")
    return [], []


def model_config_from_args(args, merged):
    config = canonical_model_config(merged["model"])
    config.gradient_checkpointing = args.gradient_checkpointing
    config.active_modalities = list(normalize_modalities(getattr(args, "active_modalities", CANONICAL_MODALITIES)))
    for flag in ARCH_ABLATION_FLAGS:
        config[flag] = bool(getattr(args, flag, True))
    if not config.use_modality_prior:
        config.use_prior_guidance = False
    elif "use_prior_guidance" in merged["model"]:
        config.use_prior_guidance = bool(merged["model"]["use_prior_guidance"])
    else:
        config.use_prior_guidance = bool(args.mod_aux_weight > 0)
    return config


def main(argv=None):
    args, merged = parse_args(argv)
    for key in ("data_root", "list_dir"):
        path = Path(getattr(args, key)).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"{key} directory does not exist: {path}")
        setattr(args, key, str(path))
    if args.output_dir in (None, "auto"):
        if args.run_id:
            output = Path(args.run_root) / args.run_id
        elif args.resume:
            output = RunLayout.from_checkpoint(args.resume).root
        else:
            output = generate_run_dir(
                args.run_root,
                merged["model"].get("model_name", "SplitFuse"),
                seed=args.seed,
            )
    else:
        output = Path(args.output_dir)
    output = output.resolve()
    if not args.resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("Run directory is not empty; choose a new run-id or use --resume")
    if args.resume:
        if (RunLayout.from_checkpoint(args.resume).root != output or not is_final_checkpoint(
                args.resume, merged["model"].get("model_name", "SplitFuse"), args.seed)):
            raise ValueError("Resume from the final model/seed checkpoint into its original run directory")
    args.output_dir = str(output)
    args.model_name = merged["model"].get("model_name", "SplitFuse")
    config = model_config_from_args(args, merged)
    torch.set_num_threads(args.cpu_threads)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    seed_everything(args.seed, args.deterministic)
    model = model_from_config(config, img_size=args.img_size, num_classes=4)
    if args.pretrained:
        model.load_pretrained_encoders(args.pretrained)
    elif getattr(args, "init_weights", None):
        _load_initial_weights(model, args.init_weights)
    return Trainer(model, args, output).fit()


if __name__ == "__main__":
    main()
