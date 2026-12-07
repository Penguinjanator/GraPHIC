#!/usr/bin/env python3
"""Assemble a clean, SHA-256-verified Hugging Face / Zenodo release directory
(`out/release_stage4a_v3/`) containing:
  - README.md (Hugging Face / Zenodo dataset & model card)
  - graphic_foundation_loader.py (one-line Python API)
  - checkpoints/{ft,scratch}/{*.pt, norm_stats.npz, shootout_results.json} + stability_classifier.pt
  - episodes_manifest.json + relabel_summary.json + SHA256SUMS.txt
  - Optional tar.gz archive of the 1,926 clean-TOF steady .npz episodes (--bundle-episodes)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="out/release_stage4a_v3")
    ap.add_argument("--bundle-episodes", action="store_true", help="Create episodes_1926_clean_tof.tar (~674 MB)")
    args = ap.parse_args()

    out = REPO_ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    ckpt_ft_dst = out / "checkpoints" / "surrogate_s4a_clean_log10_ft"
    ckpt_sc_dst = out / "checkpoints" / "surrogate_s4a_clean_log10_scratch"
    ckpt_ft_dst.mkdir(parents=True, exist_ok=True)
    ckpt_sc_dst.mkdir(parents=True, exist_ok=True)

    # 1. Card + loader
    shutil.copy2(REPO_ROOT / "surrogate-models" / "DATASET_CARD.md", out / "README.md")
    shutil.copy2(REPO_ROOT / "surrogate-models" / "graphic_foundation_loader.py", out / "graphic_foundation_loader.py")

    # 2. Checkpoints + norm_stats + stability_classifier
    ft_src = REPO_ROOT / "out/surrogate_s4a_clean_log10_ft"
    sc_src = REPO_ROOT / "out/surrogate_s4a_clean_log10_scratch"
    for fn in ("ufno-2d.pt", "transolver.pt", "norm_stats.npz", "shootout_results.json"):
        shutil.copy2(ft_src / fn, ckpt_ft_dst / fn)
    for fn in ("ufno-2d.pt", "transolver.pt", "transolver-xl.pt", "norm_stats.npz", "shootout_results.json"):
        shutil.copy2(sc_src / fn, ckpt_sc_dst / fn)
    shutil.copy2(ft_src / "stability_classifier.pt", out / "checkpoints" / "stability_classifier.pt")
    shutil.copy2(REPO_ROOT / "out/stability_classifier_report.json", out / "stability_classifier_report.json")
    shutil.copy2(REPO_ROOT / "out/cft_hempt_cleanv2_s4a_clean_labels/relabel_summary.json", out / "relabel_summary.json")

    # 3. Episodes manifest (1,926 clean-TOF .npz files) + optional uncompressed tar (files are already compressed npz!)
    ep_dir = REPO_ROOT / "out/cft_hempt_cleanv2_s4a_clean_labels/episodes"
    ep_files = sorted(ep_dir.glob("*.npz"))
    manifest = {
        "release": "GraPHIC-CleanV2-Stage4A-v3",
        "n_episodes": len(ep_files),
        "total_bytes": sum(p.stat().st_size for p in ep_files),
        "gcs_episodes_uri": "gs://opencft-runs-853160588996/mdo/cft_hempt_cleanv2_s4a_clean_labels/episodes",
        "gcs_checkpoints_ft_uri": "gs://opencft-runs-853160588996/surrogates/cft_hempt_cleanv2_s4a_clean_log10_ft",
        "gcs_checkpoints_scratch_uri": "gs://opencft-runs-853160588996/surrogates/cft_hempt_cleanv2_s4a_clean_log10_scratch",
        "episodes": [p.name for p in ep_files],
    }
    (out / "episodes_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    if args.bundle_episodes:
        tar_path = out / "episodes_1926_clean_tof.tar"
        with tarfile.open(tar_path, "w") as tf:
            for p in ep_files:
                tf.add(p, arcname=f"episodes/{p.name}")
        print(f"[release] Bundled {len(ep_files)} episodes into {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB)")

    # 4. SHA256SUMS.txt for every file in release dir
    sums = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(out).as_posix()
            sums.append(f"{_sha256(p)}  {rel}")
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    print(f"[release] Assembled {out} with {len(sums)} SHA-256 verified artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
