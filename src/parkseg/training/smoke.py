"""A genuine, bounded smoke update on acquired ParkSeg12k samples."""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from PIL import Image

from parkseg.models.registry import build_segformer
from parkseg.validation.metrics import binary_metrics


def _tensor(row: dict[str, object], size: int) -> tuple[torch.Tensor, torch.Tensor]:
    rgb = row["rgb"].convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    image = np.asarray(rgb, dtype=np.float32) / 255.0
    mask_image = row["mask"]
    if mask_image.mode not in {"L", "1"}:
        mask_image = mask_image.convert("L")
    mask = np.asarray(mask_image.resize((size, size), Image.Resampling.NEAREST))
    target = (mask > 0).astype(np.int64)
    return torch.from_numpy(image.transpose(2, 0, 1).copy()), torch.from_numpy(target.copy())


def run_smoke(dataset_path: Path, size: int = 64) -> dict[str, object]:
    """Perform one gradient step and evaluate on a separate acquired sample."""
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    dataset = load_from_disk(str(dataset_path))
    if len(dataset) < 2:
        raise ValueError("Smoke training requires at least two acquired samples (one train, one validation).")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    model = build_segformer("segformer-b0-rgb", pretrained=False).to(device)
    train_x, train_y = _tensor(dataset[0], size)
    valid_x, valid_y = _tensor(dataset[1], size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    logits = model(pixel_values=train_x.unsqueeze(0).to(device)).logits
    logits = F.interpolate(logits, size=train_y.shape, mode="bilinear", align_corners=False)
    loss = F.cross_entropy(logits, train_y.unsqueeze(0).to(device))
    loss.backward()
    optimizer.step()
    model.eval()
    with torch.no_grad():
        valid_logits = model(pixel_values=valid_x.unsqueeze(0).to(device)).logits
        valid_logits = F.interpolate(valid_logits, size=valid_y.shape, mode="bilinear", align_corners=False)
        validation_loss = F.cross_entropy(valid_logits, valid_y.unsqueeze(0).to(device))
        probabilities = valid_logits.softmax(dim=1)[0, 1].cpu().numpy()
    metrics = binary_metrics(probabilities, valid_y.numpy())
    run_id = datetime.now(UTC).strftime("smoke-%Y%m%dT%H%M%SZ")
    checkpoint = Path("artifacts/checkpoints") / f"{run_id}.pt"
    report = Path("artifacts/metrics") / f"{run_id}.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_id": "segformer-b0-rgb", "state_dict": model.cpu().state_dict(), "input_size": size, "seed": 17}, checkpoint)
    record = {"run_id": run_id, "kind": "smoke", "dataset": "UTEL-UIUC/parkseg12k", "source_split": "train", "train_sample_index": 0, "validation_sample_index": 1, "input_size": size, "optimizer_steps": 1, "device": str(device), "train_loss": float(loss.detach().cpu()), "validation_loss": float(validation_loss.cpu()), "validation_metrics": metrics, "geographic_claim": False, "status": "completed", "checkpoint": str(checkpoint)}
    report.write_text(json.dumps(record, indent=2) + "\n")
    return record
