"""Create a compact, auditable Parquet manifest from a downloaded HF split."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_from_disk
from PIL import Image
from scipy import ndimage


def _image_digest(image: Image.Image) -> str:
    array = np.asarray(image)
    digest = hashlib.sha256()
    digest.update(image.mode.encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _corrupt_record(source_split: str, index: int, acquisition: dict[str, object]) -> dict[str, object]:
    return {
        "sample_id": f"parkseg12k-{source_split}-{index:06d}",
        "dataset_id": "UTEL-UIUC/parkseg12k",
        "dataset_revision": acquisition.get("revision"),
        "source_split": source_split,
        "rgb_asset": f"dataset://UTEL-UIUC/parkseg12k/{source_split}/{index}/rgb",
        "nir_asset": f"dataset://UTEL-UIUC/parkseg12k/{source_split}/{index}/nir",
        "mask_asset": f"dataset://UTEL-UIUC/parkseg12k/{source_split}/{index}/mask",
        "width": None, "height": None,
        "rgb_sha256": None, "nir_sha256": None, "mask_sha256": None,
        "foreground_coverage": None, "connected_component_count": None,
        "city_id": None, "geography_status": "unavailable", "bbox": None, "crs": None,
        "imagery_source": None, "acquisition_date": None, "geographic_provenance": None,
        "annotation_provenance": "UTEL dataset; mask annotations derived from adjusted PRN and OSM data",
        "declared_dataset_license": acquisition.get("declared_license"),
        "dataset_license_evidence_uri": acquisition.get("license_evidence_uri"),
        "dataset_citation": acquisition.get("citation"),
        "quality_flags": ["corrupt_sample"], "mask_binary": False, "benchmark_eligible": False,
        "rgb_size": None, "nir_size": None, "rgb_nir_aligned_by_dimensions": False,
        "rgb_mode": None, "nir_mode": None, "mask_mode": None,
    }


def prepare_manifest(dataset_dir: Path, output: Path, source_split: str) -> dict[str, object]:
    dataset = load_from_disk(str(dataset_dir))
    split_acquisition = dataset_dir.parent / f"acquisition-{source_split}.json"
    acquisition_path = split_acquisition if split_acquisition.exists() else dataset_dir.parent / "acquisition.json"
    acquisition = json.loads(acquisition_path.read_text()) if acquisition_path.exists() else {}
    records: list[dict[str, object]] = []
    for index in range(len(dataset)):
        try:
            row = dataset[index]
            rgb_original = row["rgb"]
            rgb = rgb_original.convert("RGB")
            nir = row["nir"]
            mask = row["mask"]
            mask_array = np.asarray(mask)
            if mask_array.ndim == 3:
                mask_array = mask_array[..., 0]
            values = np.unique(mask_array)
            foreground = mask_array > 0
            height, width = mask_array.shape[:2]
            flags: list[str] = []
            mask_binary = set(values.tolist()).issubset({0, 1, 255})
            if not mask_binary:
                flags.append(f"mask_values:{','.join(map(str, values.tolist()))}")
            if not foreground.any():
                flags.append("empty_mask")
            rgb_nir_aligned = rgb.size == nir.size
            if not rgb_nir_aligned or rgb.size != (width, height):
                flags.append("spatial_dimension_mismatch")
            records.append({
                "sample_id": f"parkseg12k-{source_split}-{index:06d}",
                "dataset_id": "UTEL-UIUC/parkseg12k",
                "dataset_revision": acquisition.get("revision"),
                "source_split": source_split,
                "rgb_asset": f"dataset://UTEL-UIUC/parkseg12k/{source_split}/{index}/rgb",
                "nir_asset": f"dataset://UTEL-UIUC/parkseg12k/{source_split}/{index}/nir",
                "mask_asset": f"dataset://UTEL-UIUC/parkseg12k/{source_split}/{index}/mask",
                "width": width, "height": height,
                "rgb_sha256": _image_digest(rgb),
                "nir_sha256": _image_digest(nir),
                "mask_sha256": _image_digest(mask),
                "foreground_coverage": float(foreground.mean()),
                "connected_component_count": int(ndimage.label(foreground)[1]),
                "city_id": None, "geography_status": "unavailable",
                "bbox": None, "crs": None, "imagery_source": None,
                "acquisition_date": None,
                "geographic_provenance": None,
                "annotation_provenance": "UTEL dataset; mask annotations derived from adjusted PRN and OSM data",
                "declared_dataset_license": acquisition.get("declared_license"),
                "dataset_license_evidence_uri": acquisition.get("license_evidence_uri"),
                "dataset_citation": acquisition.get("citation"),
                "quality_flags": flags,
                "mask_binary": mask_binary,
                "benchmark_eligible": False,
                "rgb_size": list(rgb.size), "nir_size": list(nir.size),
                "rgb_nir_aligned_by_dimensions": rgb_nir_aligned,
                "rgb_mode": rgb_original.mode, "nir_mode": nir.mode, "mask_mode": mask.mode,
            })
        except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError):
            records.append(_corrupt_record(source_split, index, acquisition))
    by_checksum: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        checksum = record["rgb_sha256"]
        if checksum:
            by_checksum.setdefault(str(checksum), []).append(index)
    duplicate_groups = [indices for indices in by_checksum.values() if len(indices) > 1]
    for indices in duplicate_groups:
        for index in indices:
            records[index]["quality_flags"].append("duplicate_rgb_checksum")
    table = pa.Table.from_pylist(records)
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output, compression="zstd")
    return {
        "rows": len(records),
        "corrupt_samples": sum("corrupt_sample" in record["quality_flags"] for record in records),
        "empty_masks": sum("empty_mask" in record["quality_flags"] for record in records),
        "dimension_mismatches": sum("spatial_dimension_mismatch" in record["quality_flags"] for record in records),
        "exact_duplicate_groups": len(duplicate_groups),
        "output": str(output),
        "dataset_revision": acquisition.get("revision"),
        "dataset_columns": dataset.column_names,
    }
