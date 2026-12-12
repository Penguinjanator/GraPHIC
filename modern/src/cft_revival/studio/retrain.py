"""Local, explicit fine-tuning. Keep the reference bundle immutable."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np

from . import models, validation


def split(dataset):
    groups = {}
    for path in sorted(dataset.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            if "fundamental_objectives" not in d or d["fundamental_objectives"].shape != (4,):
                raise ValueError(f"Expected CFT fundamental objectives in {path.name}")
            # Keep repeats together, including measurements at different resolutions.
            key = (
                str(d["design_id"])
                if "design_id" in d
                else hashlib.sha256(d["global_params"].tobytes()).hexdigest()
            )
            groups.setdefault(key, []).append(path)
    if len(groups) < 3:
        raise ValueError(
            "Collect at least three distinct qualified designs for training and holdout."
        )
    keys = sorted(groups, key=lambda k: hashlib.sha256(k.encode()).hexdigest())
    cut = max(1, round(len(keys) * 0.2))
    return tuple([path for k in part for path in groups[k]] for part in (keys[cut:], keys[:cut]))


def retrain(repo: Path, dataset: Path | None, epochs: int, device: str):
    if epochs < 1:
        raise ValueError("Epochs must be positive")
    root = validation.data_dir(repo)
    train, test = split(dataset or root / "episodes")
    import torch

    sys.path.insert(0, str(repo / "surrogate-models"))
    sys.path.insert(0, str(repo))
    from common.dataset import apply_normalization, collate_surrogate_batch
    from common.losses import PlasmaSurrogateLoss
    from graphic_foundation_loader import load_v3_ensemble

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    torch.manual_seed(42)
    src = models.model_root(repo)
    ensemble = load_v3_ensemble(src / models.FT, src / models.SCRATCH, stability_ckpt=None)
    criterion = PlasmaSurrogateLoss()

    def loss_for(path, stats, model):
        with np.load(path, allow_pickle=False) as data:
            sample = {
                k: torch.tensor(data[k], dtype=torch.float32)
                for k in ("grid_inputs", "plasma_mask", "target_fields", "global_params")
            }
            sample["target_objectives"] = torch.tensor(
                data["fundamental_objectives"], dtype=torch.float32
            )
            # The Twin was trained on a fixed 97 × 129 input. Preserve native
            # measurements and restrict predictions to shared physical nodes.
            shape = sample["grid_inputs"].shape[-2:]
            native = sample["plasma_mask"]
            if shape != (97, 129):
                from MDO.scripts.build_stage4a_full_plan import _build_single_input

                if shape != (49, 65) or "params_json" not in data:
                    raise ValueError("Expected canonical or Studio CFT episode")
                grid, mask, gp = _build_single_input(json.loads(str(data["params_json"])))
                if not np.allclose(gp, data["global_params"]):
                    raise ValueError("Mismatched episode parameters")
                sample["grid_inputs"] = torch.from_numpy(grid)
                sample["plasma_mask"] = torch.from_numpy(mask)
        b = collate_surrogate_batch([apply_normalization(sample, stats)]).to(device)
        pred = model(b, mode="full_field")
        if shape != (97, 129):
            b.grid_inputs = b.grid_inputs[:, :, ::2, ::2]
            b.plasma_mask = b.plasma_mask[:, :, ::2, ::2] * native.to(device)[None]
            for key in ("field_mean", "field_logvar"):
                value = getattr(pred, key)
                if value is not None:
                    if value.ndim == 3:
                        value = value.reshape(1, 97, 129, -1).permute(0, 3, 1, 2)
                    setattr(pred, key, value[:, :, ::2, ::2])
        return criterion(pred, b)[0]

    def score(model, stats):
        model.eval()
        with torch.no_grad():
            losses = []
            for path in test:
                losses.append(loss_for(path, stats, model).item())
            return float(np.mean(losses))

    report = {
        "base": src.name,
        "epochs": epochs,
        "training": [p.name for p in train],
        "holdout": [p.name for p in test],
        "holdout_loss": {},
    }
    dest = root / "candidates" / uuid.uuid4().hex[:12]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "bundle"
        for name in models.FILES:
            if name.endswith((".npz", "classifier.pt")):
                (stage / name).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(src / name, stage / name)
        for tag, model, stats in ensemble.members:
            folder = models.FT if tag.startswith("ft_") else models.SCRATCH
            method = {
                "ufno": "ufno-2d",
                "transolver": "transolver",
                "transolver_xl": "transolver-xl",
            }[tag.split("_", 1)[1]]
            name = f"{folder}/{method}.pt"
            model.to(device)
            before = score(model, stats)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
            for _ in range(epochs):
                model.train()
                for i in torch.randperm(len(train)).tolist():
                    opt.zero_grad(set_to_none=True)
                    loss = loss_for(train[i], stats, model)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
            after = score(model, stats)
            print(f"{tag} · holdout loss {before:.5g} → {after:.5g}", flush=True)
            report["holdout_loss"][tag] = {"before": before, "after": after}
            ckpt = torch.load(src / name, map_location="cpu", weights_only=True)
            torch.save({**ckpt, "state_dict": model.cpu().state_dict()}, stage / name)
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        stage.rename(dest)
    return dest
