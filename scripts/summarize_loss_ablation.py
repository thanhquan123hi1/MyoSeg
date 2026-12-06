#!/usr/bin/env python3
"""Summarize MyoPS++ SplitFuse Loss Ablation results into CSVs and baseline Markdown tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np


SEEDS = (1234, 1098, 1024, 2026)

# Ordered in logical L0..L4 order for cumulative tables, plus execution wave metadata.
VARIANTS = [
    {
        "code": "L0",
        "tag": "L0_Base_CE_Dice",
        "label": "L0 (Base CE + Dice)",
        "yaml": "training/config/ablation_loss/l0_base_ce_dice.yaml",
        "para": "22.83M",
    },
    {
        "code": "L1",
        "tag": "L1_No_HierDice",
        "label": "L1 (w/o HierDice)",
        "yaml": "training/config/ablation_loss/l1_no_hier_dice.yaml",
        "para": "22.83M",
    },
    {
        "code": "L2",
        "tag": "L2_No_BoundaryDT",
        "label": "L2 (w/o BoundaryDT)",
        "yaml": "training/config/ablation_loss/l2_no_boundary_dt.yaml",
        "para": "22.83M",
    },
    {
        "code": "L3",
        "tag": "L3_No_ModAux",
        "label": "L3 (w/o ModAux)",
        "yaml": "training/config/ablation_loss/l3_no_mod_aux.yaml",
        "para": "22.83M",
    },
    {
        "code": "L4",
        "tag": "L4_No_ProtoContrast",
        "label": "L4 (w/o ProtoContrast)",
        "yaml": "training/config/ablation_loss/l4_no_proto_contrast.yaml",
        "para": "22.83M",
    },
    {
        "code": "L5",
        "tag": "L5_Plus_HierDice",
        "label": "L5 (+ HierDice)",
        "yaml": "training/config/ablation_loss/l5_plus_hier_dice.yaml",
        "para": "22.83M",
    },
    {
        "code": "L6",
        "tag": "L6_Plus_BoundaryDT",
        "label": "L6 (+ BoundaryDT)",
        "yaml": "training/config/ablation_loss/l6_plus_boundary_dt.yaml",
        "para": "22.83M",
    },
    {
        "code": "L7",
        "tag": "L7_Plus_ModAux",
        "label": "L7 (+ ModAux)",
        "yaml": "training/config/ablation_loss/l7_plus_mod_aux.yaml",
        "para": "22.83M",
    },
    {
        "code": "L8",
        "tag": "L8_Plus_ProtoContrast",
        "label": "L8 (+ ProtoContrast)",
        "yaml": "training/config/ablation_loss/l8_plus_proto_contrast.yaml",
        "para": "22.83M",
    },
    {
        "code": "L9",
        "tag": "L9_Pair_HierDice_ProtoContrast",
        "label": "L9 (+ HierDice + ProtoContrast)",
        "yaml": "training/config/ablation_loss/l9_pair_hier_proto.yaml",
        "para": "22.83M",
    },
    {
        "code": "L10",
        "tag": "L10_Pair_HierDice_ModAux",
        "label": "L10 (+ HierDice + ModAux)",
        "yaml": "training/config/ablation_loss/l10_pair_hier_mod_aux.yaml",
        "para": "22.83M",
    },
    {
        "code": "L11",
        "tag": "L11_Pair_ModAux_ProtoContrast",
        "label": "L11 (+ ModAux + ProtoContrast)",
        "yaml": "training/config/ablation_loss/l11_pair_mod_aux_proto.yaml",
        "para": "22.83M",
    },
    {
        "code": "L12",
        "tag": "L12_Pair_HierDice_BoundaryDT",
        "label": "L12 (+ HierDice + BoundaryDT)",
        "yaml": "training/config/ablation_loss/l12_pair_hier_boundary_dt.yaml",
        "para": "22.83M",
    },
    {
        "code": "L13",
        "tag": "L13_Pair_BoundaryDT_ProtoContrast",
        "label": "L13 (+ BoundaryDT + ProtoContrast)",
        "yaml": "training/config/ablation_loss/l13_pair_boundary_dt_proto.yaml",
        "para": "22.83M",
    },
    {
        "code": "L14",
        "tag": "L14_Pair_BoundaryDT_ModAux",
        "label": "L14 (+ BoundaryDT + ModAux)",
        "yaml": "training/config/ablation_loss/l14_pair_boundary_dt_mod_aux.yaml",
        "para": "22.83M",
    },
]

BASELINES_TOP = [
    {
        "name": "MyoPS-Net",
        "para": "119.28M",
        "scar_dice": "68.91 ± 1.12",
        "scar_hd": "9.65 ± 1.65",
        "edema_dice": "72.75 ± 0.87",
        "edema_hd": "13.96 ± 1.06",
        "myo_dice": "87.17 ± 0.17",
        "myo_hd": "3.06 ± 0.09",
        "avg_dice": "70.83 ± 0.96",
        "avg_hd": "11.80 ± 0.96",
    },
    {
        "name": "I-MMSeg",
        "para": "84.98M",
        "scar_dice": "67.37 ± 1.12",
        "scar_hd": "9.65 ± 1.30",
        "edema_dice": "71.59 ± 0.77",
        "edema_hd": "12.21 ± 0.36",
        "myo_dice": "87.97 ± 0.20",
        "myo_hd": "2.67 ± 0.05",
        "avg_dice": "69.48 ± 0.86",
        "avg_hd": "10.93 ± 0.67",
    },
]

OURS_FULL = {
    "name": "**Ours (Full Loss)**",
    "csv_name": "Ours (Full Loss)",
    "para": "**22.83M**",
    "csv_para": "22.83M",
    "scar_dice": "**71.15 ± 0.22**",
    "scar_hd": "**8.62 ± 1.74**",
    "edema_dice": "**73.50 ± 0.51**",
    "edema_hd": "**13.54 ± 0.46**",
    "myo_dice": "**88.35 ± 0.15**",
    "myo_hd": "**2.67 ± 0.07**",
    "avg_dice": "**72.33 ± 0.35**",
    "avg_hd": "**11.08 ± 0.66**",
    "raw": {
        "scar_dice": (71.15, 0.22),
        "scar_hd": (8.62, 1.74),
        "edema_dice": (73.50, 0.51),
        "edema_hd": (13.54, 0.46),
        "myo_dice": (88.35, 0.15),
        "myo_hd": (2.67, 0.07),
        "avg_dice": (72.33, 0.35),
        "avg_hd": (11.08, 0.66),
    },
}

METRIC_SPECS = [
    ("scar_dice", lambda d: d["scar"]["mean_dice"] * 100.0),
    ("scar_hd", lambda d: d["scar"]["mean_hd95_mm"]),
    ("edema_dice", lambda d: d["edema_inclusive"]["mean_dice"] * 100.0),
    ("edema_hd", lambda d: d["edema_inclusive"]["mean_hd95_mm"]),
    ("myo_dice", lambda d: d["myocardial_ring"]["mean_dice"] * 100.0),
    ("myo_hd", lambda d: d["myocardial_ring"]["mean_hd95_mm"]),
    ("avg_dice", lambda d: d["avg_pathology_inclusive_dice"] * 100.0),
    ("avg_hd", lambda d: d["avg_pathology_inclusive_hd95_mm"]),
]


def fmt_pm(values: list[float]) -> tuple[float, float, str]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return mean, std, f"{mean:.2f} ± {std:.2f}"


def load_variant(run_root: Path, variant: dict, project_root: Path) -> dict | None:
    tag = variant["tag"]
    seed_rows = []
    for seed in SEEDS:
        metrics_path = run_root / f"SplitFuse_{tag}_seed{seed}" / f"logs_SplitFuse_seed{seed}" / "test_results" / "metrics.json"
        if not metrics_path.is_file():
            return None
        with metrics_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        row = {"seed": str(seed)}
        for key, getter in METRIC_SPECS:
            row[key] = float(getter(data))
        row["edema_excl_dice"] = float(data["edema"]["mean_dice"] * 100.0)
        row["edema_excl_hd"] = float(data["edema"]["mean_hd95_mm"])
        row["use_prior_guidance"] = bool(data.get("training_config", {}).get("mod_aux_weight", 0.25) > 0)
        seed_rows.append(row)

    # Create staging bundle info & per-variant summary directory
    variant_summary_dir = run_root / "summaries" / tag
    variant_summary_dir.mkdir(parents=True, exist_ok=True)
    yaml_src = project_root / variant["yaml"]
    if yaml_src.is_file():
        shutil.copy2(yaml_src, variant_summary_dir / yaml_src.name)

    stats = {}
    for key, _ in METRIC_SPECS:
        mean, std, pm = fmt_pm([r[key] for r in seed_rows])
        stats[key] = {"mean": mean, "std": std, "pm": pm}
    for extra in ("edema_excl_dice", "edema_excl_hd"):
        mean, std, pm = fmt_pm([r[extra] for r in seed_rows])
        stats[extra] = {"mean": mean, "std": std, "pm": pm}

    # Write four_seeds_summary.csv
    csv_path = variant_summary_dir / "four_seeds_summary.csv"
    fieldnames = [
        "seed",
        "scar_dice_pct",
        "scar_hd95_mm",
        "edema_incl_dice_pct",
        "edema_incl_hd95_mm",
        "myocardium_ring_dice_pct",
        "myocardium_ring_hd95_mm",
        "avg_pathology_incl_dice_pct",
        "avg_pathology_incl_hd95_mm",
        "edema_excl_dice_pct",
        "edema_excl_hd95_mm",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in seed_rows:
            writer.writerow({
                "seed": r["seed"],
                "scar_dice_pct": f"{r['scar_dice']:.4f}",
                "scar_hd95_mm": f"{r['scar_hd']:.4f}",
                "edema_incl_dice_pct": f"{r['edema_dice']:.4f}",
                "edema_incl_hd95_mm": f"{r['edema_hd']:.4f}",
                "myocardium_ring_dice_pct": f"{r['myo_dice']:.4f}",
                "myocardium_ring_hd95_mm": f"{r['myo_hd']:.4f}",
                "avg_pathology_incl_dice_pct": f"{r['avg_dice']:.4f}",
                "avg_pathology_incl_hd95_mm": f"{r['avg_hd']:.4f}",
                "edema_excl_dice_pct": f"{r['edema_excl_dice']:.4f}",
                "edema_excl_hd95_mm": f"{r['edema_excl_hd']:.4f}",
            })
        writer.writerow({
            "seed": "Mean ± Std (ddof=1)",
            "scar_dice_pct": stats["scar_dice"]["pm"],
            "scar_hd95_mm": stats["scar_hd"]["pm"],
            "edema_incl_dice_pct": stats["edema_dice"]["pm"],
            "edema_incl_hd95_mm": stats["edema_hd"]["pm"],
            "myocardium_ring_dice_pct": stats["myo_dice"]["pm"],
            "myocardium_ring_hd95_mm": stats["myo_hd"]["pm"],
            "avg_pathology_incl_dice_pct": stats["avg_dice"]["pm"],
            "avg_pathology_incl_hd95_mm": stats["avg_hd"]["pm"],
            "edema_excl_dice_pct": stats["edema_excl_dice"]["pm"],
            "edema_excl_hd95_mm": stats["edema_excl_hd"]["pm"],
        })

    return {
        "variant": variant,
        "seed_rows": seed_rows,
        "stats": stats,
        "csv_path": csv_path,
    }


def render_seed_table(res: dict) -> str:
    tag = res["variant"]["tag"]
    lines = [
        f"| {tag} | Scar Dice ↑ | Scar HD ↓ | Edema Dice ↑ | Edema HD ↓ | Myocardium Dice ↑ | Myocardium HD ↓ | Avg. pathology Dice ↑ | Avg. pathology HD ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in res["seed_rows"]:
        lines.append(
            f"| `{r['seed']}` | {r['scar_dice']:.2f} | {r['scar_hd']:.2f} | "
            f"{r['edema_dice']:.2f} | {r['edema_hd']:.2f} | "
            f"{r['myo_dice']:.2f} | {r['myo_hd']:.2f} | "
            f"{r['avg_dice']:.2f} | {r['avg_hd']:.2f} |"
        )
    s = res["stats"]
    lines.append(
        f"| **Avg** | **{s['scar_dice']['pm']}** | **{s['scar_hd']['pm']}** | "
        f"**{s['edema_dice']['pm']}** | **{s['edema_hd']['pm']}** | "
        f"**{s['myo_dice']['pm']}** | **{s['myo_hd']['pm']}** | "
        f"**{s['avg_dice']['pm']}** | **{s['avg_hd']['pm']}** |"
    )
    return "\n".join(lines)


def render_baseline_table(completed: list[dict]) -> str:
    lines = [
        "| Methods / Models | Para | Scar Dice ↑ | Scar HD ↓ | Edema Dice ↑ | Edema HD ↓ | Myocardium Dice ↑ | Myocardium HD ↓ | Avg. pathology Dice ↑ | Avg. pathology HD ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in BASELINES_TOP:
        lines.append(
            f"| {b['name']} | {b['para']} | {b['scar_dice']} | {b['scar_hd']} | "
            f"{b['edema_dice']} | {b['edema_hd']} | {b['myo_dice']} | {b['myo_hd']} | "
            f"{b['avg_dice']} | {b['avg_hd']} |"
        )
    for res in completed:
        v = res["variant"]
        s = res["stats"]
        lines.append(
            f"| {v['label']} | {v['para']} | {s['scar_dice']['pm']} | {s['scar_hd']['pm']} | "
            f"{s['edema_dice']['pm']} | {s['edema_hd']['pm']} | "
            f"{s['myo_dice']['pm']} | {s['myo_hd']['pm']} | "
            f"{s['avg_dice']['pm']} | {s['avg_hd']['pm']} |"
        )
    o = OURS_FULL
    lines.append(
        f"| {o['name']} | {o['para']} | {o['scar_dice']} | {o['scar_hd']} | "
        f"{o['edema_dice']} | {o['edema_hd']} | {o['myo_dice']} | {o['myo_hd']} | "
        f"{o['avg_dice']} | {o['avg_hd']} |"
    )
    return "\n".join(lines)


def render_delta_vs_l0_table(by_code: dict[str, dict]) -> str:
    if "L0" not in by_code:
        return "_Waiting for L0..._"
    l0 = by_code["L0"]["stats"]
    lines = [
        "| Variant (+1 Aux Loss vs L0) | Scar Dice (Δ) | Scar HD (Δ) | Edema Dice (Δ) | Edema HD (Δ) | Myo Dice (Δ) | Myo HD (Δ) | Avg. path Dice (Δ) | Avg. path HD (Δ) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `L0` (Base CE + Dice) | {l0['scar_dice']['pm']} | {l0['scar_hd']['pm']} | {l0['edema_dice']['pm']} | {l0['edema_hd']['pm']} | {l0['myo_dice']['pm']} | {l0['myo_hd']['pm']} | {l0['avg_dice']['pm']} | {l0['avg_hd']['pm']} |",
    ]
    for code in ("L5", "L6", "L7", "L8"):
        if code not in by_code:
            continue
        res = by_code[code]
        v = res["variant"]
        s = res["stats"]
        cells = []
        for k in ("scar_dice", "scar_hd", "edema_dice", "edema_hd", "myo_dice", "myo_hd", "avg_dice", "avg_hd"):
            diff = s[k]["mean"] - l0[k]["mean"]
            cells.append(f"{s[k]['pm']} ({diff:+.2f})")
        lines.append(f"| {v['label']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_pairwise_table(by_code: dict[str, dict]) -> str:
    pair_codes = [c for c in ("L9", "L10", "L11", "L12", "L13", "L14") if c in by_code]
    if not pair_codes:
        return "_No pairwise combinations (L9–L14) completed yet._"
    l0 = by_code["L0"]["stats"] if "L0" in by_code else None
    o_raw = OURS_FULL["raw"]
    lines = [
        "| Pair Variant (`L9`–`L14`) | Scar Dice ↑ | Scar HD ↓ | Edema Dice ↑ | Edema HD ↓ | Myo Dice ↑ | Myo HD ↓ | Avg. path Dice (Δ vs L0 / Ours) | Avg. path HD (Δ vs L0 / Ours) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for code in pair_codes:
        res = by_code[code]
        v = res["variant"]
        s = res["stats"]
        d_l0 = f"{s['avg_dice']['mean'] - l0['avg_dice']['mean']:+.2f}" if l0 else "n/a"
        d_ours = f"{s['avg_dice']['mean'] - o_raw['avg_dice'][0]:+.2f}"
        h_l0 = f"{s['avg_hd']['mean'] - l0['avg_hd']['mean']:+.2f}" if l0 else "n/a"
        h_ours = f"{s['avg_hd']['mean'] - o_raw['avg_hd'][0]:+.2f}"
        lines.append(
            f"| {v['label']} | {s['scar_dice']['pm']} | {s['scar_hd']['pm']} | "
            f"{s['edema_dice']['pm']} | {s['edema_hd']['pm']} | "
            f"{s['myo_dice']['pm']} | {s['myo_hd']['pm']} | "
            f"{s['avg_dice']['pm']} ({d_l0} / {d_ours}) | {s['avg_hd']['pm']} ({h_l0} / {h_ours}) |"
        )
    o = OURS_FULL
    lines.append(
        f"| {o['name']} | {o['scar_dice']} | {o['scar_hd']} | {o['edema_dice']} | {o['edema_hd']} | "
        f"{o['myo_dice']} | {o['myo_hd']} | {o['avg_dice']} | {o['avg_hd']} |"
    )
    return "\n".join(lines)


def render_loo_vs_ours_table(by_code: dict[str, dict]) -> str:
    o_raw = OURS_FULL["raw"]
    lines = [
        "| Variant (Leave-One-Out vs Ours) | Scar Dice (Δ vs Ours) | Scar HD (Δ vs Ours) | Edema Dice (Δ vs Ours) | Edema HD (Δ vs Ours) | Myo Dice (Δ vs Ours) | Myo HD (Δ vs Ours) | Avg. path Dice (Δ vs Ours) | Avg. path HD (Δ vs Ours) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for code in ("L1", "L2", "L3", "L4"):
        if code not in by_code:
            continue
        res = by_code[code]
        v = res["variant"]
        s = res["stats"]
        cells = []
        for k in ("scar_dice", "scar_hd", "edema_dice", "edema_hd", "myo_dice", "myo_hd", "avg_dice", "avg_hd"):
            diff = s[k]["mean"] - o_raw[k][0]
            cells.append(f"{s[k]['pm']} ({diff:+.2f})")
        lines.append(f"| {v['label']} | " + " | ".join(cells) + " |")
    o = OURS_FULL
    lines.append(
        f"| {o['name']} | {o['scar_dice']} | {o['scar_hd']} | {o['edema_dice']} | {o['edema_hd']} | {o['myo_dice']} | {o['myo_hd']} | {o['avg_dice']} | {o['avg_hd']} |"
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default="outputs/myopspp_unet2d_roi128_1mm/loss_ablation")
    parser.add_argument("--focus-tag", default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    run_root = (project_root / args.run_root).resolve() if not Path(args.run_root).is_absolute() else Path(args.run_root)
    summaries_root = run_root / "summaries"
    summaries_root.mkdir(parents=True, exist_ok=True)

    completed = []
    for variant in VARIANTS:
        res = load_variant(run_root, variant, project_root)
        if res is not None:
            completed.append(res)

    # Write cumulative loss_ablation_summary.csv
    cum_csv = summaries_root / "loss_ablation_summary.csv"
    with cum_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "Method",
            "Para",
            "Scar_Dice",
            "Scar_HD95",
            "Edema_Dice",
            "Edema_HD95",
            "Myocardium_Dice",
            "Myocardium_HD95",
            "Avg_Pathology_Dice",
            "Avg_Pathology_HD95",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for b in BASELINES_TOP:
            writer.writerow({
                "Method": b["name"],
                "Para": b["para"],
                "Scar_Dice": b["scar_dice"],
                "Scar_HD95": b["scar_hd"],
                "Edema_Dice": b["edema_dice"],
                "Edema_HD95": b["edema_hd"],
                "Myocardium_Dice": b["myo_dice"],
                "Myocardium_HD95": b["myo_hd"],
                "Avg_Pathology_Dice": b["avg_dice"],
                "Avg_Pathology_HD95": b["avg_hd"],
            })
        for res in completed:
            v = res["variant"]
            s = res["stats"]
            writer.writerow({
                "Method": v["label"],
                "Para": v["para"],
                "Scar_Dice": s["scar_dice"]["pm"],
                "Scar_HD95": s["scar_hd"]["pm"],
                "Edema_Dice": s["edema_dice"]["pm"],
                "Edema_HD95": s["edema_hd"]["pm"],
                "Myocardium_Dice": s["myo_dice"]["pm"],
                "Myocardium_HD95": s["myo_hd"]["pm"],
                "Avg_Pathology_Dice": s["avg_dice"]["pm"],
                "Avg_Pathology_HD95": s["avg_hd"]["pm"],
            })
        o = OURS_FULL
        writer.writerow({
            "Method": o["csv_name"],
            "Para": o["csv_para"],
            "Scar_Dice": f"{o['raw']['scar_dice'][0]:.2f} ± {o['raw']['scar_dice'][1]:.2f}",
            "Scar_HD95": f"{o['raw']['scar_hd'][0]:.2f} ± {o['raw']['scar_hd'][1]:.2f}",
            "Edema_Dice": f"{o['raw']['edema_dice'][0]:.2f} ± {o['raw']['edema_dice'][1]:.2f}",
            "Edema_HD95": f"{o['raw']['edema_hd'][0]:.2f} ± {o['raw']['edema_hd'][1]:.2f}",
            "Myocardium_Dice": f"{o['raw']['myo_dice'][0]:.2f} ± {o['raw']['myo_dice'][1]:.2f}",
            "Myocardium_HD95": f"{o['raw']['myo_hd'][0]:.2f} ± {o['raw']['myo_hd'][1]:.2f}",
            "Avg_Pathology_Dice": f"{o['raw']['avg_dice'][0]:.2f} ± {o['raw']['avg_dice'][1]:.2f}",
            "Avg_Pathology_HD95": f"{o['raw']['avg_hd'][0]:.2f} ± {o['raw']['avg_hd'][1]:.2f}",
        })

    # Write cumulative loss_ablation_summary.md
    by_code = {res["variant"]["code"]: res for res in completed}
    cum_md = summaries_root / "loss_ablation_summary.md"
    md_parts = [
        "# MyoPS++ Loss Function Ablation Summary (`SplitFuse`, `L0`–`L14`)",
        "",
        "## 1. Cumulative Comparison Table (`L0`–`L14` vs Baselines & `Ours`)",
        "",
        render_baseline_table(completed),
        "",
        "## 2. Single-Component Addition Analysis (`L5`–`L8` vs `L0`)",
        "",
        render_delta_vs_l0_table(by_code),
        "",
        "## 3. Pairwise Combination Analysis (`L9`–`L14` vs `L0` & `Ours`)",
        "",
        render_pairwise_table(by_code),
        "",
        "## 4. Leave-One-Out Analysis (`L1`–`L4` vs `Ours Full Loss`)",
        "",
        render_loo_vs_ours_table(by_code),
        "",
        "## 5. Per-Seed Breakdowns (`1234, 1098, 1024, 2026`)",
        "",
    ]
    for res in completed:
        md_parts.append(f"### `{res['variant']['tag']}`")
        md_parts.append("")
        md_parts.append(render_seed_table(res))
        md_parts.append("")
    cum_md.write_text("\n".join(md_parts), encoding="utf-8")

    if args.focus_tag:
        for res in completed:
            if res["variant"]["tag"] == args.focus_tag:
                print("\n=== PER-SEED TABLE ===")
                print(render_seed_table(res))
                break
    print("\n=== CUMULATIVE BASELINE TABLE ===")
    print(render_baseline_table(completed))


if __name__ == "__main__":
    main()
