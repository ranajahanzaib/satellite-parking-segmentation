"""Verify author-supplied geography against stable sample IDs and checksums."""

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping


def apply_geographic_evidence(manifest: Iterable[Mapping[str, object]], assignments: Iterable[Mapping[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Apply only unambiguous assignments whose checksum and evidence source match."""
    rows = [dict(row) for row in manifest]
    by_id: dict[str, dict[str, object]] = {}
    duplicate_manifest_ids: set[str] = set()
    for row in rows:
        sample_id = str(row.get("sample_id", ""))
        if not sample_id:
            continue
        if sample_id in by_id:
            duplicate_manifest_ids.add(sample_id)
        by_id[sample_id] = row
    candidates: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    conflicts: list[str] = []
    for assignment in assignments:
        sample_id = str(assignment.get("sample_id", ""))
        row = by_id.get(sample_id)
        city_id = str(assignment.get("city_id", "")).strip()
        evidence_uri = str(assignment.get("evidence_uri", "")).strip()
        bbox = assignment.get("bbox")
        valid_bbox = True
        if bbox is not None:
            try:
                coordinates = [float(value) for value in bbox]
                valid_bbox = len(coordinates) == 4 and all(math.isfinite(value) for value in coordinates) and coordinates[0] < coordinates[2] and coordinates[1] < coordinates[3] and bool(assignment.get("crs"))
            except (TypeError, ValueError):
                valid_bbox = False
        if not row or sample_id in duplicate_manifest_ids or assignment.get("rgb_sha256") != row.get("rgb_sha256") or not city_id or not evidence_uri or not valid_bbox:
            conflicts.append(sample_id or "<missing sample_id>")
            continue
        candidates[sample_id].append(assignment)
    applied = 0
    for sample_id, evidence in candidates.items():
        distinct = {
            json.dumps({key: item.get(key) for key in ("city_id", "evidence_uri", "source_description", "bbox", "crs")}, sort_keys=True)
            for item in evidence
        }
        if len(distinct) != 1:
            conflicts.append(sample_id)
            continue
        assignment = evidence[0]
        row = by_id[sample_id]
        row["city_id"] = city_id
        row["geography_status"] = "verified"
        row["geographic_provenance"] = evidence_uri
        row["geographic_source_description"] = str(assignment.get("source_description", ""))
        if assignment.get("crs"):
            row["crs"] = str(assignment["crs"])
        if assignment.get("bbox"):
            row["bbox"] = assignment["bbox"]
        applied += 1
    verified_rows = sum(row.get("geography_status") == "verified" for row in rows)
    status = "conflicting" if conflicts else "partially_verified" if verified_rows and verified_rows < len(rows) else "verified" if verified_rows == len(rows) and rows else "unavailable"
    return rows, {"status": status, "applied_assignments": applied, "verified_rows": verified_rows, "conflicting_sample_ids": sorted(set(conflicts)), "unassigned_samples": len(rows) - verified_rows}


def preserve_verified_geography(rows: Iterable[Mapping[str, object]], prior_rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    """Carry prior verified geography only when the stable ID and RGB checksum still match."""
    grouped_prior: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for prior in prior_rows:
        if prior.get("sample_id") and prior.get("geography_status") == "verified":
            grouped_prior[str(prior["sample_id"])].append(prior)
    fields = ("city_id", "geography_status", "geographic_provenance", "geographic_source_description", "bbox", "crs")
    preserved: list[dict[str, object]] = []
    for source in rows:
        row = dict(source)
        matches = grouped_prior.get(str(row.get("sample_id", "")), [])
        prior = matches[0] if len(matches) == 1 else None
        if prior and row.get("rgb_sha256") and row.get("rgb_sha256") == prior.get("rgb_sha256"):
            for field in fields:
                if field in prior:
                    row[field] = prior[field]
        preserved.append(row)
    return preserved
