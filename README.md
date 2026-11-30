# MyoSeg

MyoSeg provides **SplitFuse**, a PyTorch model for multimodal cardiac MRI segmentation. It takes aligned CINE (bSSFP), PSIR/LGE and T2-weighted images and predicts four classes.

| ID | Class |
|---:|---|
| 0 | Background |
| 1 | Normal myocardium |
| 2 | Myocardial edema excluding scar |
| 3 | Myocardial scar |

## Architecture

Each modality has its own stem and early ResNetV2 stages. The final encoder stage shares weights across modalities and uses modality-specific FiLM. SplitFuse combines the three feature streams in a multiscale contrast bottleneck and at four skip resolutions. Residual decoder blocks restore full resolution. The modality priors refine the decoder output and guide the wall-masked dynamic head during training and inference.

```mermaid
flowchart TD
    C["CINE"] --> E["Three split-early encoder branches"]
    P["PSIR/LGE"] --> E
    T["T2w"] --> E
    E --> B["Shared deep stage + FiLM"]
    B --> A["Per-modality strip and style attention"]
    A --> F["Multiscale contrast fusion"]
    E --> S["Anatomy-guided fusion at four skip levels"]
    F --> D["Full-resolution residual decoder"]
    S --> D
    E --> M["Modality prior heads"]
    M -->|"Probability maps"| R["Decoder feature refinement"]
    D --> R
    R --> H["Wall-masked dynamic head"]
    M -->|"Soft myocardial mask"| H
    H --> O["Four-class segmentation"]
```

## Setup

Install Python 3.12 and PyTorch for your device, then run the following from the repository root.

```sh
python -m pip install -r requirements.txt
```

Keep datasets, pretrained encoder weights and checkpoints outside Git. The example paths below are relative to the repository root. Substitute your own locations when needed.

## Prepare data

The default profile wraps the MyoPS++ predicted U-Net ROI export (128 × 128, 1 mm in-plane). It uses 64 training patients and 16 held-out test patients. The cache adapter verifies the export checksums and preserves the existing crop and intensities.

```sh
python -m preprocessing.myopspp_roi --src-path data/MyoPSpp_UNet2D_ROI128_1mm --dst-path data/myopspp_unet2d_roi128_1mm/cache
python -m preprocessing.verify --dataset myopspp_unet2d_roi128_1mm --data-root data/myopspp_unet2d_roi128_1mm/cache --list-dir data/myopspp_unet2d_roi128_1mm/cache/lists --no-val --label-order canonical
```

For a prebuilt MyoPS380 cache, pass `--dataset myops380 --data-root PATH_TO_CACHE` to `train.py`. The fixed 304/76 manifest is in [preprocessing/splits/myops380_no_val](preprocessing/splits/myops380_no_val). The original metadata-free MyoPS380 cache uses legacy label order. Pass `--label-order canonical` for a cache packaged with the canonical order.

## Train and resume

The [training configuration](training/config/splitfuse.yaml) defines the original 300-epoch schedule, batch size 16, AdamW with polynomial decay, and the SplitFuse objective. That objective combines weighted CE and batch Dice, hierarchical Tversky and Dice, Karimi distance-transform loss, modality supervision and prototype contrastive loss.

```sh
python train.py --run-id splitfuse-1024 --seed 1024 --amp bf16 --pretrained weights/R50-ViT-B_16.npz
```

Use a smaller `--batch-size` if needed. Keep `--accum-steps 1` because the objective reduces several terms across the whole batch. Supply the original arguments and `--resume` to continue a run initiated in this repo. A saved checkpoint restores the encoder initialization, optimizer, scheduler and RNG state.

```sh
python train.py --run-id splitfuse-1024 --seed 1024 --amp bf16 --resume outputs/myopspp_unet2d_roi128_1mm/runs/splitfuse-1024/checkpoints/splitfuse_seed1024.pt
```

Use `--init-weights PATH_TO_CHECKPOINT` to start a new run from a compatible checkpoint. `--epochs-per-run 1` pauses after one additional epoch while keeping the configured learning-rate schedule.

## Evaluate or predict

A completed checkpoint from the fixed-budget protocol can be evaluated on its locked test split. The evaluator writes per-case metrics and prediction masks.

```sh
python test.py --checkpoint outputs/myopspp_unet2d_roi128_1mm/runs/splitfuse-1024/checkpoints/splitfuse_seed1024.pt --data-root data/myopspp_unet2d_roi128_1mm/cache --amp bf16
```

For a standalone checkpoint, also pass `--list-dir PATH_TO_TRAIN_AND_TEST_MANIFESTS --output-dir PATH_TO_NEW_RESULTS`. Reproducing checkpoint metrics requires the cache and split hashes saved with that checkpoint.

To predict a single triplet, provide co-registered NIfTI volumes. A MyoPS++ checkpoint expects an already localized and normalized 128 × 128 ROI on the 1 mm in-plane grid. The output mask stays on that grid. A MyoPS380 checkpoint accepts aligned native volumes with an explicit `--normalization` matching training.

```sh
python predict.py --checkpoint weights/myopspp_splitfuse_seed1024.pt --cine data/case_C0.nii.gz --lge data/case_LGE.nii.gz --t2w data/case_T2.nii.gz --output outputs/case_mask.nii.gz
```

## Results

SplitFuse was developed as `SplitA-FullRes-M2Plus` in SCAR (`558d887`). The original model checkpoints load with strict tensor matching. It has **22,830,666 trainable parameters**, of which approximately **22.72M** are used for inference.

| Test protocol | Seeds | Mean pathology Dice ↑ | Mean pathology HD95 ↓ |
|---|---:|---:|---:|
| MyoPS++ ROI128, 16 patients | 1234, 1024, 1098, 2026 | 72.33 ± 0.35% | 11.08 ± 0.66 mm |
| MyoPS380, 76 patients | 1024 | 75.21% | 3.88 voxels |

The table averages scar and edema-inclusive metrics. Edema-inclusive combines edema and scar. The MyoPS++ row records the original four-seed experiment on the predicted ROI. The MyoPS380 row was reproduced from the supplied checkpoint on its original locked cache. During migration, the original model and SplitFuse produced identical masks and per-case metrics on both local test sets using the same supplied checkpoints and inputs. The local MyoPS++ cache had a different byte checksum from the original run, so that comparison establishes implementation parity on the local copy.

## Tests

```sh
python -m pytest -q
```
