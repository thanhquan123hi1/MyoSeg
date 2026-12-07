#!/usr/bin/env python3
"""Summarize Progressive Architecture Ablation (A0 -> A3 -> Full SplitFuse) into CSV and Markdown tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np


DEFAULT_SEEDS = (1234, 1098, 1024, 2026)

VARIANTS = [
    {
        "code": "A0",
        "tag": "A0_Baseline",
        "label": "A0 (Baseline)",
        "yaml": "training/config/ablation_arch/a0_baseline.yaml",
        "para": "15.29M",
    },
    {
        "code": "A1",
        "tag": "A1_Plus_SplitEarly",
        "label": "A1 (+ Split-Early & Full-Res Stem)",
        "yaml": "training/config/ablation_arch/a1_plus_split_early.yaml",
        "para": "18.24M",
    },
    {
        "code": "A2",
        "tag": "A2_Plus_ContrastFusion",
        "label": "A2 (+ Contrast Fusion)",
        "yaml": "training/config/ablation_arch/a2_plus_contrast_fusion.yaml",
        "para": "22.31M",
    },
    {
        "code": "A3",
        "tag": "A3_Plus_PriorGuidance",
        "label": "A3 (+ Modality Prior Guidance)",
        "yaml": "training/config/ablation_arch/a3_plus_prior_guidance.yaml",
        "para": "22.60M",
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
    "code": "A4",
    "name": "**Ours (Full SplitFuse: + Dynamic Head)**",
    "csv_name": "Ours (Full SplitFuse: + Dynamic Head)",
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
    if len(arr) > 1:
        std = float(np.std(arr, ddof=1))
        return mean, std, f"{mean:.2f} ± {std:.2f}"
    return mean, 0.0, f"{mean:.2f}"


def load_variant(
    run_root: Path,
    variant: dict,
    project_root: Path,
    seeds: tuple[int, ...],
    require_all_seeds: bool = False,
) -> dict | None:
    tag = variant["tag"]
    seed_rows = []
    para_str = variant["para"]
    for seed in seeds:
        run_dir = run_root / f"SplitFuse_{tag}_seed{seed}"
        log_dir = run_dir / f"logs_SplitFuse_seed{seed}"
        metrics_path = log_dir / "test_results" / "metrics.json"
        if not metrics_path.is_file():
            if require_all_seeds:
                return None
            continue
        with metrics_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        cfg_json = log_dir / "config.json"
        if cfg_json.is_file():
            with cfg_json.open("r", encoding="utf-8") as cf:
                c_data = json.load(cf)
            if "parameters" in c_data:
                para_str = f"{int(c_data['parameters']) / 1e6:.2f}M"
        row = {"seed": str(seed)}
        for key, getter in METRIC_SPECS:
            row[key] = float(getter(data))
        row["edema_excl_dice"] = float(data["edema"]["mean_dice"] * 100.0)
        row["edema_excl_hd"] = float(data["edema"]["mean_hd95_mm"])
        seed_rows.append(row)

    if not seed_rows:
        return None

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

    csv_path = variant_summary_dir / "seeds_summary.csv"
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
            "seed": f"Summary (n={len(seed_rows)})",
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
        "variant": dict(variant, para=para_str),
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
        f"| **Avg (n={len(res['seed_rows'])})** | **{s['scar_dice']['pm']}** | **{s['scar_hd']['pm']}** | "
        f"**{s['edema_dice']['pm']}** | **{s['edema_hd']['pm']}** | "
        f"**{s['myo_dice']['pm']}** | **{s['myo_hd']['pm']}** | "
        f"**{s['avg_dice']['pm']}** | **{s['avg_hd']['pm']}** |"
    )
    return "\n".join(lines)


def render_progressive_table(completed: list[dict]) -> str:
    lines = [
        "| Progressive Stage (Baseline → Full) | Para | Scar Dice ↑ | Scar HD ↓ | Edema Dice ↑ | Edema HD ↓ | Myocardium Dice ↑ | Myocardium HD ↓ | Avg. pathology Dice ↑ | Avg. pathology HD ↓ |",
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


def render_stepwise_delta_table(completed: list[dict]) -> str:
    if not completed:
        return "_No architecture ablation runs completed yet._"
    lines = [
        "| Stage | Para | Avg. pathology Dice ↑ | Δ vs Prev Step | Δ vs A0 Baseline | Avg. pathology HD ↓ | Δ HD vs Prev Step |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    a0_dice = completed[0]["stats"]["avg_dice"]["mean"] if completed[0]["variant"]["code"] == "A0" else None
    prev_dice = None
    prev_hd = None
    for res in completed:
        v = res["variant"]
        s = res["stats"]
        cur_d = s["avg_dice"]["mean"]
        cur_h = s["avg_hd"]["mean"]
        d_prev = "—" if prev_dice is None else f"{cur_d - prev_dice:+.2f}"
        d_a0 = "—" if (a0_dice is None or v["code"] == "A0") else f"{cur_d - a0_dice:+.2f}"
        h_prev = "—" if prev_hd is None else f"{cur_h - prev_hd:+.2f}"
        lines.append(f"| {v['label']} | {v['para']} | {s['avg_dice']['pm']} | {d_prev} | {d_a0} | {s['avg_hd']['pm']} | {h_prev} |")
        prev_dice, prev_hd = cur_d, cur_h

    o = OURS_FULL
    o_d, o_h = o["raw"]["avg_dice"][0], o["raw"]["avg_hd"][0]
    d_prev = "—" if prev_dice is None else f"{o_d - prev_dice:+.2f}"
    d_a0 = "—" if a0_dice is None else f"{o_d - a0_dice:+.2f}"
    h_prev = "—" if prev_hd is None else f"{o_h - prev_hd:+.2f}"
    lines.append(f"| {o['name']} | {o['para']} | {o['avg_dice']} | **{d_prev}** | **{d_a0}** | {o['avg_hd']} | **{h_prev}** |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", default="outputs/myopspp_unet2d_roi128_1mm/arch_ablation")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--require-all-seeds", action="store_true", default=False)
    parser.add_argument("--focus-tag", default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    run_root = (project_root / args.run_root).resolve() if not Path(args.run_root).is_absolute() else Path(args.run_root)
    summaries_root = run_root / "summaries"
    summaries_root.mkdir(parents=True, exist_ok=True)

    seeds = tuple(args.seeds)
    completed = []
    for variant in VARIANTS:
        res = load_variant(run_root, variant, project_root, seeds=seeds, require_all_seeds=args.require_all_seeds)
        if res is not None:
            completed.append(res)

    cum_csv = summaries_root / "arch_ablation_summary.csv"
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

    cum_md = summaries_root / "arch_ablation_summary.md"
    md_parts = [
        "# Progressive Architecture Ablation Summary (`A0` Baseline → `Full SplitFuse`)",
        "",
        "## 1. Progressive Build-Up Table (`A0`–`A3` → `Full`)",
        "",
        render_progressive_table(completed),
        "",
        "## 2. Step-by-Step Gain Analysis",
        "",
        render_stepwise_delta_table(completed),
        "",
        "## 3. Per-Seed Breakdowns",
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
    print("\n=== PROGRESSIVE ARCHITECTURE ABLATION TABLE ===")
    print(render_progressive_table(completed))


if __name__ == "__main__":
    main()
