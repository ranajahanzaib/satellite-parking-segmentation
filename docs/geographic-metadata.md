# Geographic metadata status

**Current state: unavailable in the public ParkSeg12k viewer schema.** The schema inspected on 2026-11-29 exposes `mask`, `rgb`, and `nir` image fields. It does not expose city IDs, coordinates, bounding boxes, CRS, imagery provider or acquisition date.

The canonical manifest keeps these values null. The `geography_status` field is `unavailable`; the benchmark eligibility flag is false. Never infer location from visual appearance, row order or model output.

Author-supplied metadata can be checked against the canonical manifest with `uv run parkseg geography import-evidence evidence.json --dry-run`. The JSON is either a list or an object with an `assignments` list. Each assignment requires `sample_id`, the manifest's exact `rgb_sha256`, `city_id` and an `evidence_uri`; optional `bbox` values must be four finite ordered coordinates with an explicit `crs`. Conflicting or stale checksums abort writes. Omitted samples remain null/unavailable. A successful import updates the canonical manifest, and later split-manifest preparation carries verified fields forward only when both stable sample ID and RGB checksum still match.

Example format (illustrative structure only; these values are not ParkSeg evidence):

```json
{
  "assignments": [
    {
      "sample_id": "parkseg12k-train-000001",
      "rgb_sha256": "<exact manifest checksum>",
      "city_id": "<author-verified city identifier>",
      "evidence_uri": "<authoritative source record>",
      "source_description": "<how this record establishes the assignment>"
    }
  ]
}
```

Only assignments marked verified can be used in city split audits. Conflicts and missing assignments fail closed.
