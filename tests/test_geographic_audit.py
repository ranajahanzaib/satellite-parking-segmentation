from parkseg.splitting.audit import audit_group_splits


def test_city_overlap_fails_closed() -> None:
    rows = [
        {"sample_id": "a", "split": "train", "city_id": "city-1", "geography_status": "verified"},
        {"sample_id": "b", "split": "test", "city_id": "city-1", "geography_status": "verified"},
    ]
    audit = audit_group_splits(rows)
    assert audit["eligible"] is False
    assert audit["city_overlap"] == ["city-1"]


def test_missing_geography_is_unavailable_not_assigned() -> None:
    rows = [{"sample_id": "a", "split": "train", "city_id": None, "geography_status": "unavailable"}]
    audit = audit_group_splits(rows)
    assert audit["eligible"] is False
    assert audit["status"] == "unavailable"
    assert audit["missing_geography_records"] == 1


def test_disjoint_verified_city_splits_pass() -> None:
    rows = [
        {"sample_id": "a", "split": "train", "city_id": "city-a", "geography_status": "verified"},
        {"sample_id": "b", "split": "validation", "city_id": "city-b", "geography_status": "verified"},
        {"sample_id": "c", "split": "test", "city_id": "city-c", "geography_status": "verified"},
    ]
    assert audit_group_splits(rows)["eligible"] is True


def test_exact_duplicate_image_across_splits_fails() -> None:
    rows = [
        {"sample_id": "a", "split": "train", "city_id": "city-a", "geography_status": "verified", "rgb_sha256": "same-pixels"},
        {"sample_id": "b", "split": "test", "city_id": "city-b", "geography_status": "verified", "rgb_sha256": "same-pixels"},
    ]
    audit = audit_group_splits(rows)
    assert audit["eligible"] is False
    assert audit["duplicate_image_overlap"] == ["same-pixels"]
