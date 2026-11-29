# Leakage prevention

`parkseg.splitting.audit.audit_group_splits` fails geographic eligibility when verified city data is missing, when city IDs cross partitions or when sample IDs overlap. It does not currently detect perceptual duplicates or intersecting geospatial footprints; those audits remain prerequisites before a split can be frozen as a geographic benchmark.

Never register a geographic claim from the source split alone. Keep model exposure, dataset lineage and independently annotated targets explicit.
