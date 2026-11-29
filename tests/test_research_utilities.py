from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from affine import Affine
from rasterio.crs import CRS
from rasterio.transform import from_origin

from parkseg.evaluation.boundaries import binary_boundary_metrics
from parkseg.evaluation.objects import object_size_metrics
from parkseg.geospatial.vectors import mask_to_geodataframe
from parkseg.inference.tiling import blend_probability_tiles, run_raster_inference, tile_starts
from parkseg.postprocessing.refinement import refine_binary_mask
from parkseg.preprocessing.transforms import compute_channel_statistics, normalize_image
from parkseg.provenance.evidence import apply_geographic_evidence, preserve_verified_geography
from parkseg.training.experiment import (
    ExperimentConfig,
    run_official_split_experiment,
    split_exact_duplicate_groups,
)
from parkseg.uncertainty.entropy import normalized_predictive_entropy


def test_training_only_statistics_normalize_uint8_consistently() -> None:
    image = np.array([[[0, 255], [128, 64]]], dtype=np.uint8)
    stats = compute_channel_statistics([(image, "train")], channels=2)
    normalized = normalize_image(image, stats)
    assert stats["source_split"] == "train"
    assert np.mean(normalized, axis=(0, 1)) == pytest.approx([0, 0], abs=1e-6)
    with pytest.raises(ValueError, match="training samples only"):
        compute_channel_statistics([(image, "test")], channels=2)


def test_official_split_runner_fails_closed_on_cross_split_duplicates(tmp_path) -> None:
    import json

    from datasets import Dataset
    from PIL import Image

    train_path, test_path = tmp_path / "train", tmp_path / "test"
    image = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
    mask = Image.fromarray(np.zeros((32, 32), dtype=np.uint8))
    for path, split in ((train_path, "train"), (test_path, "test")):
        Dataset.from_list([{"rgb": image, "mask": mask, "nir": image}]).save_to_disk(str(path))
        (tmp_path / f"acquisition-{split}.json").write_text(json.dumps({"split": split, "revision": "abc", "requested_limit": 1}))
    with pytest.raises(ValueError, match="exact RGB duplicates cross the splits"):
        run_official_split_experiment(train_path, test_path, ExperimentConfig(input_size=32))


def test_official_split_runner_trains_then_records_full_split_evaluation(tmp_path, monkeypatch) -> None:
    import json

    from datasets import Dataset
    from PIL import Image

    import parkseg.training.experiment as training

    train_path, test_path = tmp_path / "train", tmp_path / "test"
    def rows(offset):
        values = []
        for index in range(2):
            rgb = np.full((32, 32, 3), offset + index, dtype=np.uint8)
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[8:20, 8:20] = 255
            values.append({"rgb": Image.fromarray(rgb), "mask": Image.fromarray(mask), "nir": Image.fromarray(rgb[:, :, 0])})
        return values
    for path, split, offset in ((train_path, "train", 10), (test_path, "test", 100)):
        Dataset.from_list(rows(offset)).save_to_disk(str(path))
        (tmp_path / f"acquisition-{split}.json").write_text(json.dumps({"split": split, "revision": "same-revision", "requested_limit": None}))

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Conv2d(3, 2, 1)

        def forward(self, *, pixel_values):
            return type("Output", (), {"logits": self.layer(pixel_values)})()

    monkeypatch.setattr(training, "build_segformer", lambda *args, **kwargs: TinyModel())
    monkeypatch.chdir(tmp_path)
    result = run_official_split_experiment(train_path, test_path, ExperimentConfig(epochs=1, input_size=32, batch_size=2))
    assert result["kind"] == "benchmark"
    assert result["benchmark_eligible"] is True
    assert result["test_evaluated_once_after_training"] is True
    assert result["train_samples"] == result["test_samples"] == 2
    assert Path(result["checkpoint"]).exists()


def test_entropy_and_tile_blending() -> None:
    entropy = normalized_predictive_entropy(np.array([[[.5]], [[.5]]]))
    assert entropy.item() == pytest.approx(1)
    blended = blend_probability_tiles((2, 3), [(0, 0, np.zeros((2, 2))), (0, 1, np.ones((2, 2)))])
    np.testing.assert_allclose(blended, [[0, .5, 1], [0, .5, 1]])


def test_tile_starts_cover_edges_without_gaps() -> None:
    starts = tile_starts(70, 32, 8)
    covered = np.zeros(70, dtype=bool)
    for start in starts:
        covered[start:min(70, start + 32)] = True
    assert covered.all()
    assert starts[0] == 0 and starts[-1] == 38


def test_windowed_raster_inference_preserves_crs_and_writes_outputs(tmp_path) -> None:
    source_path = tmp_path / "source.tif"
    mask_path = tmp_path / "mask.tif"
    probability_path = tmp_path / "probability.tif"
    image = np.zeros((3, 64, 70), dtype=np.uint8)
    image[0, :32] = 255
    with rasterio.open(source_path, "w", driver="GTiff", width=70, height=64, count=3, dtype="uint8", crs=CRS.from_epsg(3857), transform=from_origin(100, 200, 2, 2)) as destination:
        destination.write(image)

    class ThresholdModel(torch.nn.Module):
        config = type("Config", (), {"num_channels": 3})()

        def forward(self, *, pixel_values):
            first_band = pixel_values[:, 0]
            return type("Output", (), {"logits": torch.stack((0.5 - first_band, first_band - 0.5), dim=1)})()

    result = run_raster_inference(
        source_path,
        None,
        mask_path,
        probability_path,
        tile_size=32,
        overlap=8,
        model=ThresholdModel(),
        scales=(255, 255, 255),
    )
    assert result["status"] == "completed"
    assert result["tiles_processed"] > 1
    assert result["checkpoint_sha256"] is None
    assert Path(result["metadata_output"]).exists()
    with rasterio.open(mask_path) as output:
        assert output.crs == CRS.from_epsg(3857)
        assert output.transform == from_origin(100, 200, 2, 2)
        predicted = output.read(1)
        assert np.all(predicted[:32] == 1)
        assert np.all(predicted[32:] == 0)
    with rasterio.open(probability_path) as output:
        assert output.crs == CRS.from_epsg(3857)
        assert output.dtypes == ("float32",)


def test_postprocessing_and_object_recall() -> None:
    mask = np.zeros((8, 8), dtype=bool)
    mask[0, 0] = True
    mask[3:6, 3:6] = True
    refined = refine_binary_mask(mask, min_component_pixels=2)
    assert not refined[0, 0]
    assert refined[3:6, 3:6].all()
    result = object_size_metrics(refined, mask, small_object_max_pixels=4)
    assert result["by_target_size"]["small"]["recall"] == 0
    assert result["by_target_size"]["large"]["recall"] == 1


def test_object_metrics_report_fragmentation_using_iou_matching() -> None:
    target = np.zeros((6, 8), dtype=bool)
    prediction = np.zeros_like(target)
    target[1:4, 1:6] = True
    prediction[1:4, 1:3] = True
    prediction[1:4, 4:6] = True
    result = object_size_metrics(prediction, target, match_iou_threshold=0.3)
    assert result["target_components"] == 1
    assert result["predicted_components"] == 2
    assert result["matched_objects"] == 1
    assert result["fragmented_target_components"] == 1
    assert result["unmatched_prediction_components"] == 1


def test_boundary_metrics_report_pixel_tolerance_and_empty_masks() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 2:8] = True
    exact = binary_boundary_metrics(mask, mask, tolerance_pixels=1)
    assert exact["boundary_iou"] == 1
    assert exact["boundary_f1"] == 1
    assert exact["average_symmetric_surface_distance_pixels"] == 0
    empty = binary_boundary_metrics(np.zeros_like(mask), np.zeros_like(mask))
    assert empty["boundary_iou"] is None


def test_geospatial_polygon_area_is_reported_in_pixels() -> None:
    mask = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    frame = mask_to_geodataframe(mask, transform=Affine.translation(100, 200) @ Affine.scale(2, -2), crs="EPSG:3857")
    assert len(frame) == 1
    assert frame.iloc[0]["pixel_area"] == 2
    assert frame.crs.to_epsg() == 3857
    with pytest.raises(ValueError, match="source CRS"):
        mask_to_geodataframe(mask, transform=Affine.identity(), crs="")


def test_geographic_evidence_requires_matching_checksum() -> None:
    manifest = [{"sample_id": "sample-1", "rgb_sha256": "abc", "city_id": None}]
    assignments = [{"sample_id": "sample-1", "rgb_sha256": "wrong", "city_id": "city-a", "evidence_uri": "https://example.test/map"}]
    rows, audit = apply_geographic_evidence(manifest, assignments)
    assert rows[0].get("geography_status") is None
    assert audit["status"] == "conflicting"
    assert audit["conflicting_sample_ids"] == ["sample-1"]


def test_verified_geographic_evidence_and_checksum_preservation() -> None:
    manifest = [{"sample_id": "sample-1", "rgb_sha256": "abc", "city_id": None, "geography_status": "unavailable"}]
    assignment = {"sample_id": "sample-1", "rgb_sha256": "abc", "city_id": "city-a", "evidence_uri": "https://example.test/map", "bbox": [1, 2, 3, 4], "crs": "EPSG:4326"}
    verified, audit = apply_geographic_evidence(manifest, [assignment])
    assert audit["status"] == "verified"
    assert verified[0]["city_id"] == "city-a"
    refreshed = [{"sample_id": "sample-1", "rgb_sha256": "abc", "city_id": None, "geography_status": "unavailable"}]
    carried = preserve_verified_geography(refreshed, verified)
    assert carried[0]["city_id"] == "city-a"
    mismatched = preserve_verified_geography([{**refreshed[0], "rgb_sha256": "different"}], verified)
    assert mismatched[0]["geography_status"] == "unavailable"


def test_experiment_config_validates_parameters() -> None:
    config = ExperimentConfig(epochs=2, input_size=128, validation_fraction=0.25)
    config.validate()
    with pytest.raises(ValueError, match="validation_fraction"):
        ExperimentConfig(validation_fraction=1).validate()
    with pytest.raises(ValueError, match="multiple of 32"):
        ExperimentConfig(input_size=65).validate()


def test_source_holdout_keeps_exact_duplicate_groups_together() -> None:
    groups = [[0, 3], [1], [2], [4]]
    train_rows, validation_rows = split_exact_duplicate_groups(groups, validation_fraction=0.25, seed=17)
    assert set(train_rows).isdisjoint(validation_rows)
    assert ({0, 3} <= set(train_rows)) or ({0, 3} <= set(validation_rows))
    assert train_rows and validation_rows
