"""Deterministic, config-driven Track A SegFormer experiments."""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from parkseg.losses.segmentation import SUPPORTED_LOSSES, segmentation_loss
from parkseg.models.registry import build_segformer, parameter_counts
from parkseg.validation.metrics import binary_metrics


@dataclass(frozen=True)
class ExperimentConfig:
    """Parameters that affect a reproducible local experiment."""

    model_id: str = "segformer-b0-rgb"
    epochs: int = 5
    batch_size: int = 2
    input_size: int = 128
    learning_rate: float = 0.0001
    weight_decay: float = 0.01
    loss_name: str = "cross_entropy"
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    tversky_alpha: float = 0.5
    tversky_beta: float = 0.5
    loss_smooth: float = 1.0
    freeze_encoder: bool = False
    validation_fraction: float = 0.2
    seed: int = 17
    max_samples: int | None = None
    threshold: float = 0.5
    use_pretrained_encoder: bool = False
    nir_init: str = "mean"

    @classmethod
    def from_json(cls, path: Path) -> ExperimentConfig:
        values = json.loads(path.read_text())
        unknown = sorted(set(values) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"Unknown experiment configuration fields: {unknown}")
        return cls(**values)

    def validate(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive.")
        if self.input_size < 32 or self.input_size % 32:
            raise ValueError("input_size must be a multiple of 32 and at least 32.")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative.")
        if self.loss_name not in SUPPORTED_LOSSES:
            raise ValueError(f"loss_name must be one of {SUPPORTED_LOSSES}.")
        if not 0 <= self.focal_alpha <= 1 or self.focal_gamma < 0:
            raise ValueError("focal_alpha must be in [0, 1] and focal_gamma non-negative.")
        if self.tversky_alpha < 0 or self.tversky_beta < 0 or self.loss_smooth <= 0:
            raise ValueError("Tversky weights must be non-negative and loss_smooth positive.")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be strictly between zero and one.")
        if self.max_samples is not None and self.max_samples < 2:
            raise ValueError("max_samples must be at least two to create train and validation rows.")
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be in [0, 1].")


class _ImageRows(Dataset):
    def __init__(self, rows, indices: list[int], *, size: int, channels: int, augment: bool = False, seed: int = 0):
        self.rows = rows
        self.indices = indices
        self.size = size
        self.channels = channels
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, torch.Tensor]:
        row_index = self.indices[position]
        row = self.rows[row_index]
        rgb = np.asarray(row["rgb"].convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        if self.channels == 4:
            nir_image = row.get("nir")
            if nir_image is None:
                raise ValueError(f"Sample index {row_index} has no NIR channel required by the model.")
            nir_image = nir_image.resize((self.size, self.size), Image.Resampling.BILINEAR)
            nir = np.asarray(nir_image, dtype=np.float32)
            if nir.ndim == 3:
                nir = nir[..., 0]
            nir /= float(np.iinfo(np.asarray(row["nir"]).dtype).max) if np.issubdtype(np.asarray(row["nir"]).dtype, np.integer) else 255.0
            image = np.concatenate((rgb, nir[..., None]), axis=-1)
        else:
            image = rgb
        mask_image = row["mask"].convert("L").resize((self.size, self.size), Image.Resampling.NEAREST)
        target = (np.asarray(mask_image) > 0).astype(np.int64)
        if self.augment:
            rng = random.Random(self.seed + self.epoch * max(1, len(self.rows)) + row_index)
            if rng.random() < 0.5:
                image, target = image[:, ::-1], target[:, ::-1]
            if rng.random() < 0.5:
                image, target = image[::-1], target[::-1]
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), torch.from_numpy(target.copy())


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def _environment() -> dict[str, str | None]:
    packages = ("parkseg-benchmark", "torch", "transformers", "datasets", "numpy", "rasterio", "geopandas")
    values: dict[str, str | None] = {}
    for package in packages:
        try:
            values[package] = version(package)
        except PackageNotFoundError:
            values[package] = None
    return values


def _git_state() -> dict[str, object]:
    root = Path(__file__).resolve().parents[3]
    try:
        revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True, timeout=2).stdout.strip()
        status = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], check=True, capture_output=True, text=True, timeout=2).stdout
        diff = subprocess.run(["git", "-C", str(root), "diff", "--binary", "HEAD"], check=True, capture_output=True, timeout=5).stdout
        untracked = subprocess.run(["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"], check=True, capture_output=True, text=True, timeout=2).stdout.splitlines()
        digest = hashlib.sha256()
        digest.update(status.encode())
        digest.update(diff)
        for relative in untracked:
            path = root / relative
            if path.is_file():
                digest.update(relative.encode())
                digest.update(path.read_bytes())
        return {"revision": revision, "dirty": bool(status), "working_tree_sha256": digest.hexdigest()}
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None, "working_tree_sha256": None}


def _mean_defined(values: list[float | None]) -> float | None:
    defined = [value for value in values if value is not None]
    return float(np.mean(defined)) if defined else None


def split_exact_duplicate_groups(groups: list[list[int]], *, validation_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Assign exact RGB duplicate groups wholly to one deterministic partition."""
    if len(groups) < 2 or not 0 < validation_fraction < 1:
        raise ValueError("At least two unique RGB groups and a valid validation fraction are required.")
    shuffled = [sorted(group) for group in groups if group]
    if len(shuffled) < 2:
        raise ValueError("At least two unique RGB groups are required.")
    random.Random(seed).shuffle(shuffled)
    total = sum(len(group) for group in shuffled)
    target = max(1, round(total * validation_fraction))
    validation_groups: list[list[int]] = []
    validation_size = 0
    for group in shuffled[:-1]:
        if abs(validation_size + len(group) - target) <= abs(validation_size - target):
            validation_groups.append(group)
            validation_size += len(group)
    if not validation_groups:
        smallest = min(shuffled[:-1], key=len)
        validation_groups.append(smallest)
    validation_ids = {id(group) for group in validation_groups}
    train_indices = sorted(index for group in shuffled if id(group) not in validation_ids for index in group)
    valid_indices = sorted(index for group in validation_groups for index in group)
    if not train_indices or not valid_indices:
        raise ValueError("Exact duplicate grouping did not leave both training and validation samples.")
    return train_indices, valid_indices


def run_experiment(dataset_path: Path, config: ExperimentConfig) -> dict[str, object]:
    """Train and validate using deterministic source rows; never claim geographic isolation."""
    config.validate()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    dataset = load_from_disk(str(dataset_path))
    limit = min(len(dataset), config.max_samples or len(dataset))
    by_rgb_checksum: dict[str, list[int]] = {}
    sample_content_checksums: dict[int, str] = {}
    for index in range(limit):
        row = dataset[index]
        rgb = np.asarray(row["rgb"].convert("RGB"))
        digest = hashlib.sha256(f"{rgb.shape}".encode() + rgb.tobytes()).hexdigest()
        by_rgb_checksum.setdefault(digest, []).append(index)
        sample_digest = hashlib.sha256()
        for field, image in (("rgb", rgb), ("nir", np.asarray(row["nir"])), ("mask", np.asarray(row["mask"]))):
            sample_digest.update(field.encode())
            sample_digest.update(str(image.shape).encode())
            sample_digest.update(image.tobytes())
        sample_content_checksums[index] = sample_digest.hexdigest()
    train_indices, valid_indices = split_exact_duplicate_groups(list(by_rgb_checksum.values()), validation_fraction=config.validation_fraction, seed=config.seed)
    channels = 4 if config.model_id.endswith("rgbnir") else 3
    train_data = _ImageRows(dataset, train_indices, size=config.input_size, channels=channels, augment=True, seed=config.seed)
    valid_data = _ImageRows(dataset, valid_indices, size=config.input_size, channels=channels)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True, generator=generator, num_workers=0)
    valid_loader = DataLoader(valid_data, batch_size=config.batch_size, shuffle=False, num_workers=0)
    device = _device()
    model = build_segformer(config.model_id, pretrained=config.use_pretrained_encoder, nir_init=config.nir_init, freeze_encoder=config.freeze_encoder).to(device)
    model_parameters = parameter_counts(model)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=config.learning_rate, weight_decay=config.weight_decay)
    history: list[dict[str, object]] = []
    best_validation_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(config.epochs):
        train_data.epoch = epoch
        model.train()
        train_losses = []
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(pixel_values=images).logits
            logits = F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
            loss = segmentation_loss(logits, targets, name=config.loss_name, focal_alpha=config.focal_alpha, focal_gamma=config.focal_gamma, tversky_alpha=config.tversky_alpha, tversky_beta=config.tversky_beta, smooth=config.loss_smooth)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        valid_losses: list[float] = []
        image_metrics: list[dict[str, float | int | None]] = []
        with torch.no_grad():
            for images, targets in valid_loader:
                logits = model(pixel_values=images.to(device)).logits
                logits = F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
                valid_losses.append(float(segmentation_loss(logits, targets.to(device), name=config.loss_name, focal_alpha=config.focal_alpha, focal_gamma=config.focal_gamma, tversky_alpha=config.tversky_alpha, tversky_beta=config.tversky_beta, smooth=config.loss_smooth).cpu()))
                probabilities = logits.softmax(dim=1)[:, 1].cpu().numpy()
                image_metrics.extend(binary_metrics(probability, target.numpy(), threshold=config.threshold) for probability, target in zip(probabilities, targets))
        validation_loss = float(np.mean(valid_losses))
        epoch_metrics = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_losses)),
            "validation_loss": validation_loss,
            "validation_image_count": len(image_metrics),
            "metrics_aggregation": "unweighted mean across validation images; undefined image values excluded",
            "iou": _mean_defined([item["iou"] for item in image_metrics]),
            "precision": _mean_defined([item["precision"] for item in image_metrics]),
            "recall": _mean_defined([item["recall"] for item in image_metrics]),
            "f1": _mean_defined([item["f1"] for item in image_metrics]),
        }
        history.append(epoch_metrics)
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("Training produced no validation checkpoint.")
    model.load_state_dict(best_state)
    run_id = datetime.now(UTC).strftime("experiment-%Y%m%dT%H%M%SZ")
    checkpoint = Path("artifacts/checkpoints") / f"{run_id}.pt"
    report = Path("artifacts/metrics") / f"{run_id}.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.cpu() for key, value in model.state_dict().items()}
    torch.save({"model_id": config.model_id, "state_dict": state, "config": asdict(config), "input_channels": channels}, checkpoint)
    acquisition_path = dataset_path.parent / f"acquisition-{dataset_path.name}.json"
    if not acquisition_path.exists():
        acquisition_path = dataset_path.parent / "acquisition.json"
    acquisition = json.loads(acquisition_path.read_text()) if acquisition_path.exists() else {}
    fingerprint = hashlib.sha256(json.dumps(acquisition, sort_keys=True).encode())
    for index, checksum in sorted(sample_content_checksums.items()):
        fingerprint.update(f"{index}:{checksum}".encode())
    data_fingerprint = fingerprint.hexdigest()
    git_state = _git_state()
    record: dict[str, object] = {
        "run_id": run_id,
        "kind": "development_experiment",
        "status": "completed",
        "geographic_claim": False,
        "benchmark_eligible": False,
        "evaluation_track": "development_holdout_within_source_train_split",
        "dataset": acquisition.get("dataset", "local Hugging Face dataset"),
        "dataset_revision": acquisition.get("revision"),
        "dataset_fingerprint": data_fingerprint,
        "source_split": acquisition.get("split", "unknown"),
        "train_row_indices": train_indices,
        "validation_row_indices": valid_indices,
        "exact_rgb_duplicate_groups": sum(len(group) > 1 for group in by_rgb_checksum.values()),
        "near_duplicate_check": "not performed",
        "device": str(device),
        "model_parameters": model_parameters,
        "environment": _environment(),
        "git_revision": git_state["revision"],
        "git_dirty": git_state["dirty"],
        "working_tree_sha256": git_state["working_tree_sha256"],
        "config": asdict(config),
        "epochs": history,
        "best_epoch": min(history, key=lambda item: item["validation_loss"])["epoch"],
        "checkpoint": str(checkpoint),
    }
    report.write_text(json.dumps(record, indent=2) + "\n")
    return record


def run_official_split_experiment(train_path: Path, test_path: Path, config: ExperimentConfig) -> dict[str, object]:
    """Train for the configured fixed epoch count, then evaluate the official test split once."""
    config.validate()
    if config.max_samples is not None:
        raise ValueError("Official split mode requires complete acquired splits; remove max_samples from the config.")
    train_acq_path = train_path.parent / f"acquisition-{train_path.name}.json"
    test_acq_path = test_path.parent / f"acquisition-{test_path.name}.json"
    train_acq = json.loads(train_acq_path.read_text()) if train_acq_path.exists() else {}
    test_acq = json.loads(test_acq_path.read_text()) if test_acq_path.exists() else {}
    if train_acq.get("split") != "train" or test_acq.get("split") != "test":
        raise ValueError("Official split evaluation requires acquisition records for the original train and test splits.")
    train_ds, test_ds = load_from_disk(str(train_path)), load_from_disk(str(test_path))
    if not len(train_ds) or not len(test_ds):
        raise ValueError("Both official splits must contain samples.")
    def rgb_hashes(ds):
        values = set()
        for row in ds:
            image = row["rgb"].convert("RGB")
            values.add(hashlib.sha256(str((image.width, image.height)).encode() + np.asarray(image).tobytes()).hexdigest())
        return values
    if train_acq.get("revision") != test_acq.get("revision"):
        raise ValueError("Official train and test splits must come from the same upstream dataset revision.")
    overlap = rgb_hashes(train_ds) & rgb_hashes(test_ds)
    if overlap:
        raise ValueError(f"Official train/test leakage audit failed: {len(overlap)} exact RGB duplicates cross the splits.")
    channels = 4 if config.model_id.endswith("rgbnir") else 3
    train_data = _ImageRows(train_ds, list(range(len(train_ds))), size=config.input_size, channels=channels, augment=True, seed=config.seed)
    test_data = _ImageRows(test_ds, list(range(len(test_ds))), size=config.input_size, channels=channels)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True, generator=generator, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=config.batch_size, shuffle=False, num_workers=0)
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(config.seed)
    device = _device()
    model = build_segformer(config.model_id, pretrained=config.use_pretrained_encoder, nir_init=config.nir_init, freeze_encoder=config.freeze_encoder).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=config.learning_rate, weight_decay=config.weight_decay)
    history = []
    loss_args = {
        "name": config.loss_name,
        "focal_alpha": config.focal_alpha,
        "focal_gamma": config.focal_gamma,
        "tversky_alpha": config.tversky_alpha,
        "tversky_beta": config.tversky_beta,
        "smooth": config.loss_smooth,
    }
    for epoch in range(config.epochs):
        train_data.epoch = epoch; model.train(); losses = []
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = F.interpolate(model(pixel_values=images).logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
            loss = segmentation_loss(logits, targets, **loss_args); loss.backward(); optimizer.step(); losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses))})
    model.eval(); image_metrics = []; test_loss = []
    with torch.no_grad():
        for images, targets in test_loader:
            logits = F.interpolate(model(pixel_values=images.to(device)).logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
            test_loss.append(float(segmentation_loss(logits, targets.to(device), **loss_args).cpu()))
            probs = logits.softmax(dim=1)[:, 1].cpu().numpy()
            image_metrics.extend(binary_metrics(prob, target.numpy(), threshold=config.threshold) for prob, target in zip(probs, targets))
    run_id = datetime.now(UTC).strftime("official-%Y%m%dT%H%M%SZ")
    checkpoint = Path("artifacts/checkpoints") / f"{run_id}.pt"; report = Path("artifacts/metrics") / f"{run_id}.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True); report.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_id": config.model_id, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "config": asdict(config), "input_channels": channels}, checkpoint)
    full = train_acq.get("requested_limit") is None and test_acq.get("requested_limit") is None
    record = {"run_id": run_id, "kind": "benchmark" if full else "development_experiment", "status": "completed", "evaluation_track": "parkseg12k_official_train_test", "geographic_claim": False, "benchmark_eligible": full, "eligibility_reason": "complete upstream train and test splits; exact RGB leakage audit passed" if full else "bounded source split acquisition; not a full benchmark", "train_samples": len(train_ds), "test_samples": len(test_ds), "train_revision": train_acq.get("revision"), "test_revision": test_acq.get("revision"), "exact_rgb_cross_split_duplicates": 0, "device": str(device), "environment": _environment(), "git_state": _git_state(), "config": asdict(config), "training_epochs": history, "test_evaluated_once_after_training": True, "test_loss": float(np.mean(test_loss)), "test_image_count": len(image_metrics), "test_metrics_aggregation": "unweighted mean across test images; undefined image values excluded", "test_metrics": {key: _mean_defined([row[key] for row in image_metrics]) for key in ("iou", "mean_iou", "dice", "precision", "recall", "specificity", "balanced_accuracy", "pixel_accuracy", "average_precision", "pr_auc")}, "checkpoint": str(checkpoint)}
    report.write_text(json.dumps(record, indent=2) + "\n")
    return record
