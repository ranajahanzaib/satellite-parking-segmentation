"""ParkSeg CLI entry point."""

from pathlib import Path
from typing import Annotated

import typer
from rich import print

app = typer.Typer(help="Reproducible parking lot segmentation research.", no_args_is_help=True)
data = typer.Typer(help="Acquire and inspect datasets.")
geography = typer.Typer(help="Inspect verified geographic metadata.")
app.add_typer(data, name="data")
app.add_typer(geography, name="geography")


@app.command()
def doctor() -> None:
    """Report local runtime and research-data availability."""
    print({"python": __import__("sys").version.split()[0], "dataset_manifest": Path("data/manifests/parkseg12k.parquet").exists(), "geographic_benchmark": "blocked: verified city metadata unavailable"})


@data.command("inspect")
def inspect_data() -> None:
    """Inspect local canonical manifest without loading imagery into memory."""
    manifest = Path("data/manifests/parkseg12k.parquet")
    if not manifest.exists():
        raise typer.BadParameter("No manifest found. Run `parkseg data download` then `parkseg data prepare`.")
    import pyarrow.parquet as pq
    print({"path": str(manifest), "rows": pq.ParquetFile(manifest).metadata.num_rows})


@data.command("download")
def download(
    limit: Annotated[int, typer.Option(min=1)] = 32,
    all_samples: Annotated[bool, typer.Option("--all", help="Acquire the complete upstream split.")] = False,
    split: Annotated[str, typer.Option(help="Original upstream split to acquire.")] = "train",
    force: Annotated[bool, typer.Option(help="Replace a local split whose acquisition metadata differs.")] = False,
) -> None:
    """Download an explicit bounded sample from the official Hugging Face dataset."""
    if split not in {"train", "test"}:
        raise typer.BadParameter("split must match an upstream split: train or test.")
    import json
    import os
    import shutil
    output = Path("data/raw/parkseg12k")
    cache = output / ".hf_cache"
    cache.mkdir(parents=True, exist_ok=True)
    # Keep all cache writes inside the project data area by default.
    os.environ.setdefault("HF_HOME", str(output / ".hf_home"))
    os.environ.setdefault("HF_HUB_CACHE", str(cache / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache / "datasets"))
    # The download-only process does not need datasets' optional PyTorch
    # IterableDataset integration, which uses shared memory unavailable in
    # some managed containers.
    os.environ.setdefault("USE_TORCH", "0")
    from datasets import Dataset, load_dataset
    from huggingface_hub import HfApi
    output.mkdir(parents=True, exist_ok=True)
    # Streaming avoids downloading and decoding the entire collection when a
    # bounded acquisition is requested. Dataset.from_generator writes rows to
    # disk progressively instead of materializing a Python list in memory.
    info = HfApi().dataset_info("UTEL-UIUC/parkseg12k", revision="main")
    source_revision = info.sha
    stream = load_dataset("UTEL-UIUC/parkseg12k", split=split, streaming=True, cache_dir=str(cache), revision=source_revision)
    split_path = output / split
    acquisition_path = output / f"acquisition-{split}.json"
    requested_limit = None if all_samples else limit
    if split_path.exists():
        existing = json.loads(acquisition_path.read_text()) if acquisition_path.exists() else {}
        if existing.get("revision") == source_revision and existing.get("split") == split and existing.get("requested_limit") == requested_limit:
            print({**existing, "path": str(split_path), "reused": True})
            return
        if not force:
            raise typer.BadParameter(f"Refusing to overwrite {split_path}; rerun with --force to replace this acquisition.")
        if not split_path.resolve().is_relative_to(output.resolve()):
            raise typer.BadParameter("Refusing to remove a path outside the dataset directory.")
        shutil.rmtree(split_path)

    def generate_rows():
        yield from (stream if all_samples else stream.take(limit))

    ds = Dataset.from_generator(generate_rows, features=stream.features, cache_dir=str(cache))
    ds.save_to_disk(str(split_path))
    card_data = getattr(info, "card_data", None) or getattr(info, "cardData", None)
    declared_license = card_data.get("license") if isinstance(card_data, dict) else getattr(card_data, "license", None)
    acquisition = {
        "dataset": "UTEL-UIUC/parkseg12k",
        "revision": source_revision,
        "split": split,
        "requested_limit": requested_limit,
        "samples": len(ds),
        "columns": ds.column_names,
        "dataset_fingerprint": getattr(ds, "_fingerprint", None),
        "declared_license": declared_license,
        "license_evidence_uri": "https://huggingface.co/datasets/UTEL-UIUC/parkseg12k",
        "citation": getattr(info, "citation", None),
    }
    acquisition_path.write_text(json.dumps(acquisition, indent=2) + "\n")
    print({**acquisition, "path": str(split_path), "reused": False})


@data.command("prepare")
def prepare(split: str = typer.Option("train")) -> None:
    """Validate sample dimensions and write the canonical manifest."""
    if split not in {"train", "test"}:
        raise typer.BadParameter("split must match an upstream split: train or test.")
    from parkseg.datasets.manifest import prepare_manifest
    source = Path(f"data/raw/parkseg12k/{split}")
    if not source.exists():
        raise typer.BadParameter(f"Dataset split not found at {source}. Run `parkseg data download` first.")
    split_manifest = Path(f"data/manifests/parkseg12k-{split}.parquet")
    result = prepare_manifest(source, split_manifest, split)
    import pyarrow as pa
    import pyarrow.parquet as pq
    split_manifests = sorted(Path("data/manifests").glob("parkseg12k-*.parquet"))
    tables = [pq.read_table(path) for path in split_manifests]
    canonical_path = Path("data/manifests/parkseg12k.parquet")
    if canonical_path.exists():
        from parkseg.provenance.evidence import preserve_verified_geography
        prior_rows = pq.read_table(canonical_path).to_pylist()
        refreshed = pq.read_table(split_manifest)
        refreshed_rows = preserve_verified_geography(refreshed.to_pylist(), prior_rows)
        if refreshed_rows != refreshed.to_pylist():
            pq.write_table(pa.Table.from_pylist(refreshed_rows), split_manifest, compression="zstd")
            tables = [pq.read_table(path) for path in split_manifests]
        known_splits = {path.stem.rsplit("-", 1)[-1] for path in split_manifests}
        legacy_other_splits = [row for row in prior_rows if row.get("source_split") not in known_splits and row.get("source_split") != split]
        if legacy_other_splits:
            tables.append(pa.Table.from_pylist(legacy_other_splits))
    combined = pa.concat_tables(tables, promote_options="permissive") if tables else pa.table({})
    Path("data/manifests").mkdir(parents=True, exist_ok=True)
    pq.write_table(combined, canonical_path, compression="zstd")
    print({**result, "canonical_manifest": str(canonical_path), "source_splits": [path.stem.rsplit("-", 1)[-1] for path in split_manifests]})


@data.command("validate")
def validate_data() -> None:
    """Validate the canonical manifest and report duplicate image checksums."""
    manifest = Path("data/manifests/parkseg12k.parquet")
    if not manifest.exists():
        raise typer.BadParameter("No manifest found. Run `parkseg data prepare` first.")
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    table = pq.read_table(manifest)
    checksums = table["rgb_sha256"].to_pylist()
    seen: set[str] = set()
    duplicates: set[str] = set()
    for checksum in checksums:
        if checksum in seen:
            duplicates.add(checksum)
        seen.add(checksum)
    wrong_dimensions = pc.invert(pc.and_(pc.equal(table["width"], 512), pc.equal(table["height"], 512)))
    invalid_dimensions = pc.sum(pc.cast(pc.or_(pc.is_null(table["width"]), wrong_dimensions), "int64")).as_py()
    invalid_masks = pc.sum(pc.cast(pc.or_(pc.is_null(table["mask_binary"]), pc.invert(table["mask_binary"])), "int64")).as_py()
    geography = table["geography_status"].to_pylist()
    quality_flags = table["quality_flags"].to_pylist()
    report = {
        "rows": table.num_rows,
        "invalid_dimensions": invalid_dimensions or 0,
        "nonbinary_or_corrupt_masks": invalid_masks or 0,
        "corrupt_samples": sum("corrupt_sample" in flags for flags in quality_flags),
        "empty_masks": sum("empty_mask" in flags for flags in quality_flags),
        "exact_duplicate_rgb_groups": len(duplicates),
        "verified_geography_rows": sum(value == "verified" for value in geography),
        "near_duplicate_check": "not implemented",
    }
    print(report)
    if report["invalid_dimensions"] or report["nonbinary_or_corrupt_masks"]:
        raise typer.Exit(code=1)


@geography.command("inspect")
def geography_inspect() -> None:
    """Report verified geography availability in the canonical manifest."""
    manifest = Path("data/manifests/parkseg12k.parquet")
    if not manifest.exists():
        print("Geographic metadata: unavailable (no manifest). No city-held-out claims are eligible.")
        return
    import pyarrow.parquet as pq
    table = pq.read_table(manifest, columns=["geography_status", "city_id"])
    print({"records": table.num_rows, "geography_status": "inspect imported evidence records; absent assignments remain null"})


@geography.command("import-evidence")
def geography_import_evidence(
    evidence_file: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    dry_run: Annotated[bool, typer.Option(help="Validate assignments without changing the manifest.")] = False,
) -> None:
    """Import author-supplied assignments only when IDs and image checksums match."""
    import json
    import os

    import pyarrow as pa
    import pyarrow.parquet as pq

    from parkseg.provenance.evidence import apply_geographic_evidence

    manifest_path = Path("data/manifests/parkseg12k.parquet")
    if not manifest_path.exists():
        raise typer.BadParameter("No canonical manifest exists. Run `parkseg data prepare` first.")
    try:
        payload = json.loads(evidence_file.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise typer.BadParameter(f"Cannot read evidence JSON: {exc}") from exc
    assignments = payload.get("assignments") if isinstance(payload, dict) else payload
    if not isinstance(assignments, list) or not all(isinstance(item, dict) for item in assignments):
        raise typer.BadParameter("Evidence must be a JSON list or an object with an 'assignments' list.")
    source_table = pq.read_table(manifest_path)
    updated_rows, audit = apply_geographic_evidence(source_table.to_pylist(), assignments)
    print(audit)
    if audit["conflicting_sample_ids"]:
        raise typer.Exit(code=1)
    if dry_run or not audit["applied_assignments"]:
        return
    output_table = pa.Table.from_pylist(updated_rows)
    if source_table.schema.metadata:
        output_table = output_table.replace_schema_metadata(source_table.schema.metadata)
    temporary = manifest_path.with_name(f".{manifest_path.name}.tmp")
    pq.write_table(output_table, temporary, compression="zstd")
    os.replace(temporary, manifest_path)
    print({"updated_manifest": str(manifest_path), "applied_assignments": audit["applied_assignments"]})


@app.command()
def train(
    smoke: Annotated[bool, typer.Option(help="Run one real-data CPU/MPS smoke update.")] = False,
    official_split: Annotated[bool, typer.Option("--official-split", help="Train on source train and evaluate source test once after training.")] = False,
    size: Annotated[int, typer.Option(min=32, max=512)] = 64,
    config: Annotated[Path | None, typer.Option(help="JSON config for a multi-epoch experiment.")] = None,
) -> None:
    """Run a smoke update or a source-split development experiment."""
    dataset_path = Path("data/raw/parkseg12k/train")
    if not dataset_path.exists():
        raise typer.BadParameter("Acquire at least two samples with `parkseg data download --limit 8` first.")
    if smoke:
        if official_split:
            raise typer.BadParameter("--smoke cannot be combined with --official-split.")
        if config is not None:
            raise typer.BadParameter("Use either --smoke or --config, not both.")
        from parkseg.training.smoke import run_smoke
        print(run_smoke(dataset_path, size=size))
        return
    if config is None:
        raise typer.BadParameter("Provide --config configs/experiments/segformer-b0-rgb.json, or use --smoke.")
    from parkseg.training.experiment import (
        ExperimentConfig,
        run_experiment,
        run_official_split_experiment,
    )
    try:
        experiment_config = ExperimentConfig.from_json(config)
        if official_split:
            test_path = Path("data/raw/parkseg12k/test")
            if not test_path.exists():
                raise typer.BadParameter("Acquire the source test split first with `parkseg data download --split test --all`.")
            print(run_official_split_experiment(dataset_path, test_path, experiment_config))
        else:
            print(run_experiment(dataset_path, experiment_config))
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def infer(
    input_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    checkpoint: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    mask_output: Annotated[Path, typer.Option(help="Output binary-mask GeoTIFF path.")],
    probability_output: Annotated[Path, typer.Option(help="Output probability GeoTIFF path.")],
    bands: Annotated[str | None, typer.Option(help="Comma-separated one-based input bands; defaults to model channel count.")] = None,
    scales: Annotated[str | None, typer.Option(help="Optional comma-separated scale divisors, one per selected band.")] = None,
    tile_size: Annotated[int, typer.Option(min=32)] = 512,
    overlap: Annotated[int, typer.Option(min=0)] = 64,
    threshold: Annotated[float, typer.Option(min=0, max=1)] = 0.5,
    device: Annotated[str | None, typer.Option(help="cpu, mps or cuda; auto-select when omitted.")] = None,
) -> None:
    """Run tiled raster inference and preserve source georeferencing."""
    from parkseg.inference.tiling import run_raster_inference
    try:
        selected_bands = tuple(int(item.strip()) for item in bands.split(",")) if bands else None
        selected_scales = tuple(float(item.strip()) for item in scales.split(",")) if scales else None
        result = run_raster_inference(
            input_path,
            checkpoint,
            mask_output,
            probability_output,
            bands=selected_bands,
            scales=selected_scales,
            tile_size=tile_size,
            overlap=overlap,
            threshold=threshold,
            device=device,
        )
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    print(result)


if __name__ == "__main__":
    app()
