#!/usr/bin/env python3
"""Idempotently sync completed MyoPS++ Loss Ablation waves to Google Drive via gdrive CLI."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time


NCKH_V2_FOLDER_ID = "1CyCLLYVufiZARY3mcJIM6qyDKFWOzbTl"
SEEDS = (1234, 1098, 1024, 2026)

VARIANT_YAMLS = {
    "L0_Base_CE_Dice": "training/config/ablation_loss/l0_base_ce_dice.yaml",
    "L1_No_HierDice": "training/config/ablation_loss/l1_no_hier_dice.yaml",
    "L2_No_BoundaryDT": "training/config/ablation_loss/l2_no_boundary_dt.yaml",
    "L3_No_ModAux": "training/config/ablation_loss/l3_no_mod_aux.yaml",
    "L4_No_ProtoContrast": "training/config/ablation_loss/l4_no_proto_contrast.yaml",
    "L5_Plus_HierDice": "training/config/ablation_loss/l5_plus_hier_dice.yaml",
    "L6_Plus_BoundaryDT": "training/config/ablation_loss/l6_plus_boundary_dt.yaml",
    "L7_Plus_ModAux": "training/config/ablation_loss/l7_plus_mod_aux.yaml",
    "L8_Plus_ProtoContrast": "training/config/ablation_loss/l8_plus_proto_contrast.yaml",
    "L9_Pair_HierDice_ProtoContrast": "training/config/ablation_loss/l9_pair_hier_proto.yaml",
    "L10_Pair_HierDice_ModAux": "training/config/ablation_loss/l10_pair_hier_mod_aux.yaml",
    "L11_Pair_ModAux_ProtoContrast": "training/config/ablation_loss/l11_pair_mod_aux_proto.yaml",
    "L12_Pair_HierDice_BoundaryDT": "training/config/ablation_loss/l12_pair_hier_boundary_dt.yaml",
    "L13_Pair_BoundaryDT_ProtoContrast": "training/config/ablation_loss/l13_pair_boundary_dt_proto.yaml",
    "L14_Pair_BoundaryDT_ModAux": "training/config/ablation_loss/l14_pair_boundary_dt_mod_aux.yaml",
}


def run_gdrive(args: list[str], retries: int = 6) -> str:
    cmd = ["gdrive", *args]
    for attempt in range(retries):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            return proc.stdout
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        # Surface auth or sandbox permission policy errors immediately without retrying
        if (
            "needs authentication" in combined
            or "no credentials found" in combined
            or "violates the current security policy" in combined
        ):
            print(combined, file=sys.stderr)
            sys.exit(2)
        if "rateLimitExceeded" in combined or "userRateLimitExceeded" in combined or "429" in combined or "503" in combined:
            sleep_s = 5.0 * (2 ** attempt)
            print(f"[gdrive backoff {sleep_s:.0f}s] {combined[:160]}", file=sys.stderr)
            time.sleep(sleep_s)
            continue
        raise RuntimeError(f"Command {' '.join(cmd)} failed (rc={proc.returncode}):\n{combined}")
    raise RuntimeError(f"Command {' '.join(cmd)} exhausted retries")


def list_children(folder_id: str) -> dict[str, dict]:
    out = run_gdrive(["readonly", "ls", folder_id, "--max", "0", "--json"])
    data = json.loads(out)
    items = data.get("files", data) if isinstance(data, dict) else data
    mapping: dict[str, dict] = {}
    for item in items:
        if item.get("trashed"):
            continue
        name = item.get("name")
        if name and name not in mapping:
            mapping[name] = item
    return mapping


def parse_created_id(output: str, parent_id: str, name: str) -> str:
    # Try JSON first
    stripped = output.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if "id" in obj:
                return obj["id"]
        except json.JSONDecodeError:
            pass
    # Look for a Drive ID token or fall back to listing parent
    children = list_children(parent_id)
    if name in children:
        return children[name]["id"]
    m = re.search(r"([A-Za-z0-9_-]{25,})", stripped)
    if m:
        return m.group(1)
    raise RuntimeError(f"Could not determine Drive ID for {name!r} under {parent_id}; output was: {output!r}")


def ensure_folder(parent_id: str, name: str, existing: dict[str, dict] | None = None) -> str:
    if existing is None:
        existing = list_children(parent_id)
    if name in existing and existing[name].get("mimeType") == "application/vnd.google-apps.folder":
        return existing[name]["id"]
    out = run_gdrive(["mutate", "mkdir", name, "--parent", parent_id])
    folder_id = parse_created_id(out, parent_id, name)
    print(f"  [mkdir] {name} -> {folder_id}")
    return folder_id


def sync_file(local_path: Path, parent_id: str, existing: dict[str, dict], overwrite: bool = False) -> None:
    name = local_path.name
    if name in existing:
        if overwrite:
            file_id = existing[name]["id"]
            run_gdrive(["mutate", "update", file_id, str(local_path)])
            print(f"  [update] {name} ({file_id})")
        return
    run_gdrive(["mutate", "upload", str(local_path), "--parent", parent_id])
    print(f"  [upload] {name}")


def sync_directory_recursive(local_dir: Path, remote_folder_id: str, overwrite: bool = False) -> None:
    existing = list_children(remote_folder_id)
    entries = sorted(local_dir.iterdir(), key=lambda p: p.name)
    dirs = [e for e in entries if e.is_dir()]
    files = [e for e in entries if e.is_file()]
    if files:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(sync_file, f, remote_folder_id, existing, overwrite) for f in files]
            for fut in futs:
                fut.result()
    for d in dirs:
        sub_id = ensure_folder(remote_folder_id, d.name, existing)
        sync_directory_recursive(d, sub_id, overwrite=overwrite)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default="outputs/myopspp_unet2d_roi128_1mm/loss_ablation")
    parser.add_argument("--tags", nargs="*", default=None, help="Specific variant tags to sync; defaults to all completed")
    parser.add_argument("--init-only", action="store_true", help="Only create NCKH_V2/Ablation/MyoPS++ and exit")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    run_root = (project_root / args.run_root).resolve() if not Path(args.run_root).is_absolute() else Path(args.run_root)
    cache_path = run_root / "drive_folder_ids.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}

    if "myopspp_id" not in cache:
        root_children = list_children(NCKH_V2_FOLDER_ID)
        ablation_id = ensure_folder(NCKH_V2_FOLDER_ID, "Ablation", root_children)
        abl_children = list_children(ablation_id)
        myopspp_id = ensure_folder(ablation_id, "MyoPS++", abl_children)
        cache["ablation_id"] = ablation_id
        cache["myopspp_id"] = myopspp_id
        run_root.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    else:
        myopspp_id = cache["myopspp_id"]

    print(f"[Drive] Target folder NCKH_V2/Ablation/MyoPS++ ID = {myopspp_id}")
    if args.init_only:
        return

    myopspp_children = list_children(myopspp_id)
    tags = args.tags or list(VARIANT_YAMLS.keys())

    for tag in tags:
        # Only sync variants where all 4 seeds have test_results/metrics.json
        ready = all(
            (run_root / f"SplitFuse_{tag}_seed{s}" / f"logs_SplitFuse_seed{s}" / "test_results" / "metrics.json").is_file()
            for s in SEEDS
        )
        if not ready:
            continue

        print(f"[Drive] Syncing variant {tag}...")
        var_folder_id = ensure_folder(myopspp_id, tag, myopspp_children)
        var_children = list_children(var_folder_id)

        yaml_rel = VARIANT_YAMLS.get(tag)
        if yaml_rel and (project_root / yaml_rel).is_file():
            sync_file(project_root / yaml_rel, var_folder_id, var_children, overwrite=True)

        summary_csv = run_root / "summaries" / tag / "four_seeds_summary.csv"
        if summary_csv.is_file():
            sync_file(summary_csv, var_folder_id, var_children, overwrite=True)

        for seed in SEEDS:
            seed_name = f"seed{seed}"
            seed_folder_id = ensure_folder(var_folder_id, seed_name, var_children)
            local_run = run_root / f"SplitFuse_{tag}_seed{seed}"
            sync_directory_recursive(local_run, seed_folder_id, overwrite=False)

    # Always update cumulative summary files at NCKH_V2/Ablation/MyoPS++/
    myopspp_children = list_children(myopspp_id)
    for fname in ("loss_ablation_summary.csv", "loss_ablation_summary.md"):
        fpath = run_root / "summaries" / fname
        if fpath.is_file():
            sync_file(fpath, myopspp_id, myopspp_children, overwrite=True)

    print("[Drive] Sync complete!")


if __name__ == "__main__":
    main()
