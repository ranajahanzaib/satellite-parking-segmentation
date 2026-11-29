"""Geographic eligibility and leakage checks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping


def audit_group_splits(records: Iterable[Mapping[str, str | None]]) -> dict[str, object]:
    """Audit city and sample overlap. Missing verified city evidence blocks geo claims."""
    rows = list(records)
    cities: dict[str, set[str]] = {name: set() for name in ("train", "validation", "test")}
    samples: dict[str, set[str]] = {name: set() for name in cities}
    image_checksums: dict[str, set[str]] = {name: set() for name in cities}
    missing = 0
    for row in rows:
        split = row.get("split")
        if split not in cities:
            continue
        sample_id = row.get("sample_id")
        city_id = row.get("city_id") if row.get("geography_status") == "verified" else None
        if sample_id:
            samples[split].add(str(sample_id))
        checksum = row.get("rgb_sha256")
        if checksum:
            image_checksums[split].add(str(checksum))
        if city_id and sample_id:
            cities[split].add(str(city_id))
        else:
            missing += 1
    city_overlap = sorted((cities["train"] & cities["validation"]) | (cities["train"] & cities["test"]) | (cities["validation"] & cities["test"]))
    sample_overlap = sorted((samples["train"] & samples["validation"]) | (samples["train"] & samples["test"]) | (samples["validation"] & samples["test"]))
    duplicate_image_overlap = sorted((image_checksums["train"] & image_checksums["validation"]) | (image_checksums["train"] & image_checksums["test"]) | (image_checksums["validation"] & image_checksums["test"]))
    eligible = bool(rows) and missing == 0 and not city_overlap and not sample_overlap and not duplicate_image_overlap
    status = "verified" if eligible else "unavailable" if not rows or missing else "conflicting"
    return {"eligible": eligible, "status": status, "verified_city_count": len(set.union(*cities.values())) if cities else 0, "missing_geography_records": missing, "city_overlap": city_overlap, "sample_overlap": sample_overlap, "duplicate_image_overlap": duplicate_image_overlap}
