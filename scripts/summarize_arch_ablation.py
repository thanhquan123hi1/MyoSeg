#!/usr/bin/env python3
"""Summarize Official 3-Block Factorial Architecture Ablation (C04 -> A4 Full SplitFuse) into CSV and Markdown tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np


DEFAULT_SEEDS = (1234, 1098, 1024, 2026, 6868)

VARIANTS = [
    {
        "code": "C04",
        "tag": "C04_Only_DynHead",
        "label": "C04 (Base + DynHead)",
        "yaml": "training/config/ablation_arch/c04_only_dyn_head.yaml",
        "para": "15.52M",
        "bits": (False, False, False),
    },
    {
        "code": "C06",
        "tag": "C06_Pair_Split_DynHead",
        "label": "C06 (+ Split-Early & FullRes)",
        "yaml": "training/config/ablation_arch/c06_pair_split_dyn_head.yaml",
        "para": "18.47M",
        "bits": (True, False, False),
    },
    {
        "code": "C05",
        "tag": "C05_Pair_Contrast_DynHead",
        "label": "C05 (+ Contrast Fusion)",
        "yaml": "training/config/ablation_arch/c05_pair_contrast_dyn_head.yaml",
        "para": "19.57M",
        "bits": (False, True, False),
    },
    {
        "code": "C07",
        "tag": "C07_Pair_Prior_DynHead",
        "label": "C07 (+ Modality Prior)",
        "yaml": "training/config/ablation_arch/c07_pair_prior_dyn_head.yaml",
        "para": "15.81M",
        "bits": (False, False, True),
    },
    {
        "code": "C01",
        "tag": "C01_No_Prior",
        "label": "C01 (+ Split-Early + Contrast)",
        "yaml": "training/config/ablation_arch/c01_no_prior.yaml",
        "para": "22.54M",
        "bits": (True, True, False),
    },
    {
        "code": "C02",
        "tag": "C02_No_Contrast",
        "label": "C02 (+ Split-Early + Prior)",
        "yaml": "training/config/ablation_arch/c02_no_contrast.yaml",
        "para": "18.76M",
        "bits": (True, False, True),
    },
    {
        "code": "C03",
        "tag": "C03_No_SplitEarly",
        "label": "C03 (+ Contrast + Prior)",
        "yaml": "training/config/ablation_arch/c03_no_split_early.yaml",
        "para": "19.86M",
        "bits": (False, True, True),
    },
]

OURS_FULL = {
    "code": "A4",
    "tag": "A4_Full_SplitFuse",
    "label": "A4 (Full SplitFuse)",
    "yaml": "training/config/splitfuse.yaml",
    "para": "22.83M",
    "bits": (True, True, True),
    "scar_dice": "71.89 ± 0.89",
    "scar_hd": "8.68 ± 0.86",
    "edema_dice": "73.51 ± 0.76",
    "edema_hd": "13.74 ± 0.37",
    "myo_dice": "88.50 ± 0.26",
    "myo_hd": "2.67 ± 0.10",
    "avg_dice": "72.70 ± 0.73",
    "avg_hd": "11.21 ± 0.50",
    "raw": {
        "scar_dice": (71.89, 0.89),
        "scar_hd": (8.68, 0.86),
        "edema_dice": (73.51, 0.76),
        "edema_hd": (13.74, 0.37),
        "myo_dice": (88.50, 0.26),
        "myo_hd": (2.67, 0.10),
        "avg_dice": (72.70, 0.73),
        "avg_hd": (11.21, 0.50),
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


def mark(flag: bool) -> str:
    return "✓" if flag else "✗"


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
        f"| {tag} | Scar Dice ↑ | Scar HD95 ↓ | Edema Dice ↑ | Edema HD95 ↓ | Myocardium Dice ↑ | Myocardium HD95 ↓ | Avg. pathology Dice ↑ | Avg. pathology HD95 ↓ |",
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


def render_factorial_table(completed: list[dict], full_res: dict | None = None) -> str:
    lines = [
        "| SplitFuse | Split-Early & FullRes | Contrast Fusion | Modality Prior | Para | Scar Dice ↑ | Scar HD95 ↓ | Edema Dice ↑ | Edema HD95 ↓ | Myo Dice ↑ | Myo HD95 ↓ | Avg. Path Dice ↑ (Δ) | Avg. Path HD95 ↓ |",
        "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_code = {res["variant"]["code"]: res for res in completed}
    c04_dice = by_code["C04"]["stats"]["avg_dice"]["mean"] if "C04" in by_code else None

    for res in completed:
        v = res["variant"]
        s = res["stats"]
        b_s, b_c, b_p = v["bits"]
        if c04_dice is None or v["code"] == "C04":
            delta_str = "(—)"
        else:
            delta_str = f"({s['avg_dice']['mean'] - c04_dice:+.2f})"
        lines.append(
            f"| {v['label']} | {mark(b_s)} | {mark(b_c)} | {mark(b_p)} | {v['para']} | "
            f"{s['scar_dice']['pm']} | {s['scar_hd']['pm']} | "
            f"{s['edema_dice']['pm']} | {s['edema_hd']['pm']} | "
            f"{s['myo_dice']['pm']} | {s['myo_hd']['pm']} | "
            f"{s['avg_dice']['pm']} {delta_str} | {s['avg_hd']['pm']} |"
        )

    if full_res is not None:
        v = full_res["variant"]
        s = full_res["stats"]
        delta_str = "(—)" if c04_dice is None else f"({s['avg_dice']['mean'] - c04_dice:+.2f})"
        lines.append(
            f"| {v['label']} | ✓ | ✓ | ✓ | {v['para']} | "
            f"{s['scar_dice']['pm']} | {s['scar_hd']['pm']} | "
            f"{s['edema_dice']['pm']} | {s['edema_hd']['pm']} | "
            f"{s['myo_dice']['pm']} | {s['myo_hd']['pm']} | "
            f"{s['avg_dice']['pm']} {delta_str} | {s['avg_hd']['pm']} |"
        )
    else:
        o = OURS_FULL
        delta_str = "(—)" if c04_dice is None else f"({o['raw']['avg_dice'][0] - c04_dice:+.2f})"
        lines.append(
            f"| {o['label']} | ✓ | ✓ | ✓ | {o['para']} | "
            f"{o['scar_dice']} | {o['scar_hd']} | "
            f"{o['edema_dice']} | {o['edema_hd']} | "
            f"{o['myo_dice']} | {o['myo_hd']} | "
            f"{o['avg_dice']} {delta_str} | {o['avg_hd']} |"
        )
    return "\n".join(lines)


def render_main_effects_table(completed: list[dict], full_res: dict | None = None) -> str:
    by_bits: dict[tuple[bool, bool, bool], tuple[float, float]] = {}
    for res in completed:
        by_bits[res["variant"]["bits"]] = (
            res["stats"]["avg_dice"]["mean"],
            res["stats"]["avg_hd"]["mean"],
        )
    if full_res is not None:
        by_bits[(True, True, True)] = (
            full_res["stats"]["avg_dice"]["mean"],
            full_res["stats"]["avg_hd"]["mean"],
        )
    else:
        by_bits[(True, True, True)] = (
            OURS_FULL["raw"]["avg_dice"][0],
            OURS_FULL["raw"]["avg_hd"][0],
        )

    blocks = [
        ("Contrast Fusion (`C`)", 1),
        ("Split-Early & FullRes (`S`)", 0),
        ("Modality Prior (`P`)", 2),
    ]
    lines = [
        "| Block | Matched Pairs | Mean Δ Avg. Path Dice ↑ | Pairs Improved (Dice) | Mean Δ Avg. Path HD95 ↓ | Pairs Improved (HD95) |",
        "| :--- | :---: | ---: | :---: | ---: | :---: |",
    ]
    for name, idx in blocks:
        d_diffs: list[float] = []
        h_diffs: list[float] = []
        for bits, (d_off, h_off) in by_bits.items():
            if bits[idx]:
                continue
            on_bits = list(bits)
            on_bits[idx] = True
            on_key = tuple(on_bits)
            if on_key in by_bits:
                d_on, h_on = by_bits[on_key]
                d_diffs.append(d_on - d_off)
                h_diffs.append(h_on - h_off)
        if not d_diffs:
            lines.append(f"| {name} | 0 / 4 | — | — | — | — |")
            continue
        n_pairs = len(d_diffs)
        mean_d = float(np.mean(d_diffs))
        mean_h = float(np.mean(h_diffs))
        imp_d = sum(1 for x in d_diffs if x > 0)
        imp_h = sum(1 for x in h_diffs if x < 0)
        lines.append(
            f"| {name} | {n_pairs} / 4 | {mean_d:+.2f} | {imp_d} / {n_pairs} | {mean_h:+.2f} mm | {imp_h} / {n_pairs} |"
        )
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
    full_res = load_variant(run_root, OURS_FULL, project_root, seeds=seeds, require_all_seeds=args.require_all_seeds)

    cum_csv = summaries_root / "arch_ablation_summary.csv"
    with cum_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "Method",
            "Split_Early_FullRes",
            "Contrast_Fusion",
            "Modality_Prior",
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
        for res in completed:
            v = res["variant"]
            s = res["stats"]
            b_s, b_c, b_p = v["bits"]
            writer.writerow({
                "Method": v["label"],
                "Split_Early_FullRes": mark(b_s),
                "Contrast_Fusion": mark(b_c),
                "Modality_Prior": mark(b_p),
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
        if full_res is not None:
            v = full_res["variant"]
            s = full_res["stats"]
            writer.writerow({
                "Method": v["label"],
                "Split_Early_FullRes": "✓",
                "Contrast_Fusion": "✓",
                "Modality_Prior": "✓",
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
        else:
            o = OURS_FULL
            writer.writerow({
                "Method": o["label"],
                "Split_Early_FullRes": "✓",
                "Contrast_Fusion": "✓",
                "Modality_Prior": "✓",
                "Para": o["para"],
                "Scar_Dice": o["scar_dice"],
                "Scar_HD95": o["scar_hd"],
                "Edema_Dice": o["edema_dice"],
                "Edema_HD95": o["edema_hd"],
                "Myocardium_Dice": o["myo_dice"],
                "Myocardium_HD95": o["myo_hd"],
                "Avg_Pathology_Dice": o["avg_dice"],
                "Avg_Pathology_HD95": o["avg_hd"],
            })

    cum_md = summaries_root / "arch_ablation_summary.md"
    md_parts = [
        "# Architecture Ablation Summary (3-Block Factorial with Shared Dynamic Head: `C04` → `A4 Full SplitFuse`)",
        "",
        "## 1. Main Architecture Ablation Table (`C04`–`C03`, `A4`)",
        "",
        render_factorial_table(completed, full_res),
        "",
        "## 2. Main-Effect Analysis Across the 3 Contribution Blocks (4/4 Matched Pairs, `D = ON`)",
        "",
        render_main_effects_table(completed, full_res),
        "",
        "## 3. Per-Seed Breakdowns",
        "",
    ]
    for res in completed:
        md_parts.append(f"### `{res['variant']['tag']}` ({res['variant']['para']}, n={len(res['seed_rows'])})")
        md_parts.append("")
        md_parts.append(render_seed_table(res))
        md_parts.append("")
    if full_res is not None:
        md_parts.append(f"### `{full_res['variant']['tag']}` ({full_res['variant']['para']}, n={len(full_res['seed_rows'])})")
        md_parts.append("")
        md_parts.append(render_seed_table(full_res))
        md_parts.append("")
    cum_md.write_text("\n".join(md_parts), encoding="utf-8")

    if args.focus_tag:
        for res in [*completed, *([full_res] if full_res is not None else [])]:
            if res["variant"]["tag"] == args.focus_tag:
                print("\n=== PER-SEED TABLE ===")
                print(render_seed_table(res))
                break
    print("\n=== ARCHITECTURE ABLATION TABLE ===")
    print(render_factorial_table(completed, full_res))


if __name__ == "__main__":
    main()
