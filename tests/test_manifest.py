import json

import pyarrow.parquet as pq
from datasets import Dataset, Features
from datasets import Image as HFImage
from PIL import Image

from parkseg.datasets.manifest import prepare_manifest


def test_manifest_records_checksums_empty_masks_dimensions_and_license(tmp_path) -> None:
    raw_root = tmp_path / "raw"
    split_path = raw_root / "train"
    split_path.mkdir(parents=True)
    rgb = Image.new("RGB", (4, 4), (12, 30, 80))
    blank = Image.new("L", (4, 4), 0)
    target = Image.new("L", (4, 4), 0)
    for x in range(1, 3):
        for y in range(1, 3):
            target.putpixel((x, y), 255)
    dataset = Dataset.from_dict(
        {"rgb": [rgb, rgb], "nir": [Image.new("L", (4, 4), 10), Image.new("L", (3, 4), 20)], "mask": [blank, target]},
        features=Features({"rgb": HFImage(), "nir": HFImage(), "mask": HFImage()}),
    )
    dataset.save_to_disk(str(split_path))
    (raw_root / "acquisition-train.json").write_text(json.dumps({"revision": "rev-1", "declared_license": "source-card-value", "license_evidence_uri": "https://example.test/card"}))

    output = tmp_path / "manifests" / "train.parquet"
    result = prepare_manifest(split_path, output, "train")
    records = pq.read_table(output).to_pylist()
    assert result["rows"] == 2
    assert result["empty_masks"] == 1
    assert result["dimension_mismatches"] == 1
    assert result["exact_duplicate_groups"] == 1
    assert records[0]["connected_component_count"] == 0
    assert records[1]["connected_component_count"] == 1
    assert records[0]["declared_dataset_license"] == "source-card-value"
    assert records[0]["city_id"] is None
    assert records[0]["benchmark_eligible"] is False
