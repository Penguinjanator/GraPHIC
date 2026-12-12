"""Build the public inference-only Studio archive from local v3 training outputs."""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "out")
    args = parser.parse_args()
    import torch

    dest = args.root / "graphic-ai-twin-v3.zip"
    keys = (
        "method",
        "base_method",
        "model_kwargs",
        "state_dict",
        "input_channels",
        "output_channels",
        "global_param_dim",
        "num_objectives",
    )
    with zipfile.ZipFile(dest, "w") as archive:
        for variant in ("ft", "scratch"):
            folder = args.root / ("surrogate_s4a_clean_log10_" + variant)
            files = [
                "ufno-2d.pt",
                "transolver.pt",
                "norm_stats.npz",
                "stability_classifier.pt" if variant == "ft" else "transolver-xl.pt",
            ]
            for name in files:
                path = folder / name
                if name.endswith(".pt"):
                    state = torch.load(path, map_location="cpu", weights_only=True)
                    allowed = (
                        ("in_dim", "feat_mean", "feat_std", "folds")
                        if name.startswith("stability")
                        else keys
                    )
                    buf = io.BytesIO()
                    torch.save({k: state[k] for k in allowed}, buf)
                    data = buf.getvalue()
                else:
                    data = path.read_bytes()
                archive.writestr(zipfile.ZipInfo(f"{folder.name}/{name}"), data)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n")
    print(digest, dest)


if __name__ == "__main__":
    main()
